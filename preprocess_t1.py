"""Preprocess raw T1 scans for autoencoder.py. Accepts a flat scan folder or a raw BIDS dataset."""

import argparse
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import SimpleITK as sitk
import torch
from deepbet import BrainExtraction
from nilearn.datasets import load_mni152_template


SHAPE = (96, 112, 96)  # NIfTI i, j, k in RAS orientation
SPACING = (2.0, 2.0, 2.0)


def reference_grid(work):
    """Center one fixed RAS grid on the skull-stripped MNI152 template."""
    path = work / "template.nii.gz"
    nib.save(load_mni152_template(resolution=2), path)
    template = sitk.DICOMOrient(sitk.ReadImage(str(path), sitk.sitkFloat32), "RAS")
    center = template.TransformContinuousIndexToPhysicalPoint(
        [(n - 1) / 2 for n in template.GetSize()]
    )
    grid = sitk.Image(SHAPE, sitk.sitkFloat32)
    grid.SetDirection(template.GetDirection())
    grid.SetSpacing(SPACING)
    half_extent = (np.array(SHAPE) - 1) * np.array(SPACING) / 2
    grid.SetOrigin(center - np.array(grid.GetDirection()).reshape(3, 3) @ half_extent)
    return sitk.Resample(template, grid, sitk.Transform(), sitk.sitkLinear)


def rigid_alignment(fixed, moving):
    initial = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.MOMENTS,
    )
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(32)
    reg.SetMetricFixedMask(fixed > 0)
    reg.SetMetricSamplingStrategy(reg.REGULAR)
    reg.SetMetricSamplingPercentage(0.4, seed=42)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(2.0, 0.005, 180)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(initial)
    return reg.Execute(fixed, moving)


def qc_preview(anatomy, mask, template, destination):
    """Show resampled head anatomy with subject mask and template contours."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for axis, view in enumerate(axes):
        index = anatomy.shape[axis] // 2
        plane = np.take(anatomy, index, axis=axis).T
        outline = np.take(mask, index, axis=axis).T
        atlas = np.take(template, index, axis=axis).T
        view.imshow(plane, origin="lower", cmap="gray",
                    vmax=np.percentile(anatomy[mask], 99))
        view.contour(atlas, levels=[0.15 * template.max()], colors="cyan", linewidths=0.6)
        view.contour(outline, levels=[0.5], colors="orange", linewidths=0.8)
        view.axis("off")
    fig.suptitle("Orange: subject brain mask     Cyan: MNI template outline")
    fig.savefig(destination, bbox_inches="tight", dpi=120)
    plt.close(fig)


def preprocess(source, fixed, extractor, work, result):
    # Extract in canonical orientation. Use the native brain mask to fit N4.
    raw = sitk.ReadImage(str(source), sitk.sitkFloat32)
    if raw.GetDimension() != 3 or not np.isfinite(sitk.GetArrayViewFromImage(raw)).all():
        raise ValueError("expected a finite 3D anatomical scan")
    image = sitk.DICOMOrient(raw, "RAS")
    canonical, mask_path = work / "canonical.nii.gz", work / "mask.nii.gz"
    sitk.WriteImage(image, str(canonical))
    extractor.run(str(canonical), mask_path=str(mask_path))
    mask = sitk.ReadImage(str(mask_path), sitk.sitkUInt8) > 0
    # NIfTI stores the affine at lower precision than the in-memory ITK image.
    if not mask.IsCongruentImageGeometry(image, 1e-4, 1e-5) or mask.GetSize() != image.GetSize():
        raise ValueError("native extraction mask does not match the input grid")
    mask.CopyInformation(image)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([40, 30, 20])
    corrector.Execute(sitk.Shrink(image, [2] * 3), sitk.Shrink(mask, [2] * 3))
    corrected = sitk.Cast(image / sitk.Exp(corrector.GetLogBiasFieldAsImage(image)),
                          sitk.sitkFloat32)

    transform = rigid_alignment(fixed, sitk.Mask(corrected, mask))
    # Low-pass before downsampling; use nearest-neighbor for the binary labels.
    aligned = sitk.Resample(sitk.SmoothingRecursiveGaussian(corrected, 0.7),
                            fixed, transform, sitk.sitkLinear)
    aligned_mask = sitk.Resample(mask, fixed, transform, sitk.sitkNearestNeighbor)
    values = sitk.GetArrayFromImage(aligned)
    inside = sitk.GetArrayFromImage(aligned_mask).astype(bool)
    if not inside.any():
        raise ValueError("empty aligned brain mask")
    brain = values[inside]
    if not np.isfinite(brain).all() or brain.std() == 0:
        raise ValueError("invalid brain intensities after alignment")
    normalized = np.zeros_like(values)
    normalized[inside] = (brain - brain.mean()) / brain.std()
    output = sitk.GetImageFromArray(normalized)
    output.CopyInformation(fixed)
    sitk.WriteImage(output, str(result / "t1.nii.gz"))
    sitk.WriteImage(aligned_mask, str(result / "mask.nii.gz"))
    atlas = sitk.GetArrayFromImage(fixed)
    # SITK arrays are k,j,i; display and model-facing NIfTI use i,j,k.
    qc_preview(values.T, inside.T, atlas.T, result / "qc.png")
    template_mask = atlas > 0.15 * atlas.max()
    touches_edge = any(np.take(inside, [0, -1], axis=i).any() for i in range(3))
    stats = {
        "source": source.name,
        "mask_touches_edge": touches_edge,
        "template_mask_dice": float(2 * (inside & template_mask).sum()
                                    / (inside.sum() + template_mask.sum())),
    }
    (result / "qc.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def scan_list(root, exclude_ghosting):
    scans = sorted([*root.glob("sub-*_T1w.nii.gz"),
                    *root.glob("sub-*/anat/*_T1w.nii.gz"),
                    *root.glob("sub-*/ses-*/anat/*_T1w.nii.gz")])
    if exclude_ghosting:
        with (root / "participants.tsv").open() as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if not {"participant_id", "T1w", "ghost_NoGhost"} <= set(reader.fieldnames or []):
                raise ValueError("--exclude-ghosting requires the UCLA participant table")
            eligible = {r["participant_id"] for r in reader
                        if r["T1w"] == "1" and r["ghost_NoGhost"] == "No_ghost"}
        scans = [p for p in scans if p.name.split("_")[0] in eligible]
    if len({p.name for p in scans}) != len(scans):
        raise ValueError("duplicate scan names in input folder")
    return scans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="flat scan folder or raw BIDS root")
    parser.add_argument("output", type=Path, help="separate folder for processed scans")
    parser.add_argument("--limit", type=int, help="process only the first N eligible scans")
    parser.add_argument("--exclude-ghosting", action="store_true", help="apply UCLA quality flags")
    args = parser.parse_args()
    scans = scan_list(args.input, args.exclude_ghosting)
    if not scans or (args.limit is not None and args.limit < 1):
        parser.error("need eligible scans and a positive limit")
    scans = scans[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    failures = 0
    with TemporaryDirectory() as template_dir:
        fixed = reference_grid(Path(template_dir))
        extractor = BrainExtraction(no_gpu=True)
        for i, source in enumerate(scans, 1):
            dest = args.output / source.name.removesuffix(".nii.gz")
            if all((dest / name).is_file() for name in ("t1.nii.gz", "mask.nii.gz", "qc.png", "qc.json")):
                continue
            print(f"[{i}/{len(scans)}] {source.name}", flush=True)
            try:
                with TemporaryDirectory(dir=args.output) as tmp:
                    work = Path(tmp)
                    result = work / "finished"
                    result.mkdir()
                    stats = preprocess(source, fixed, extractor, work, result)
                    result.rename(dest)
                    if stats["mask_touches_edge"]:
                        print(f"Review {dest}: brain mask touches the grid boundary", file=sys.stderr)
            except Exception as exc:
                failures += 1
                print(f"{source.name}: {exc}", file=sys.stderr, flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
