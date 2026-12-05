"""Shared raw-T1 preprocessing for Amsterdam pretraining and UCLA classification.

Examples (use separate output directories for each dataset)::

    python preprocess_t1.py data/raw/ucla-la5c-t1 data/preprocessed/ucla --exclude-ghosting
    python preprocess_t1.py data/raw/aomic-id1000-t1 data/preprocessed/aomic --dataset aomic
    python preprocess_t1.py data/raw/aomic-id1000-t1 data/preprocessed/aomic --dry-run

One scan per participant is required. Use --session and/or --run to resolve
repeated acquisitions explicitly. Outputs use sub-ID/t1.nii.gz, compatible with
both existing training loaders. Raw images only: this does not ingest already
registered derivatives. QC status remains review_required until human inspection.
"""

import argparse
import csv
import hashlib
from importlib import metadata
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory


def load_libraries():
    # Keep scan planning and --help usable before MRI dependencies are installed.
    global plt, nib, np, sitk, torch, BrainExtraction, load_mni152_template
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
ARTIFACTS = ("t1.nii.gz", "mask.nii.gz", "qc.png", "qc.json", "registration.tfm")
MANIFEST_FIELDS = (
    "dataset", "participant_id", "session_id", "run_id", "source_path",
    "source_sha256", "processed_path", "diagnosis", "processing_status",
    "qc_status", "exclusion_reason", "warnings", "error",
)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    """Replace metadata atomically so interrupted runs do not leave partial JSON."""
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def write_manifest(path, rows):
    with NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def check_cache(destination, source_hash, config_hash):
    """Never treat file existence alone as proof that a previous result is usable."""
    if not destination.exists():
        return None
    if not all((destination / name).is_file() for name in ARTIFACTS):
        raise ValueError(f"Incomplete output at {destination}; use a new output directory")
    stats = json.loads((destination / "qc.json").read_text())
    if stats.get("source_sha256") != source_hash or stats.get("config_sha256") != config_hash:
        raise ValueError(f"Source or settings changed for {destination}; use a new output directory")
    expected_artifacts = set(ARTIFACTS) - {"qc.json"}
    if set(stats.get("artifact_sha256", {})) != expected_artifacts or any(
        file_hash(destination / name) != expected
        for name, expected in stats["artifact_sha256"].items()
    ):
        raise ValueError(f"Changed output at {destination}; use a new output directory")
    return stats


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
    transform = reg.Execute(fixed, moving)
    metric = float(reg.GetMetricValue())
    if not np.isfinite(metric):
        raise ValueError("non-finite registration metric")
    return transform, {
        "metric": metric,
        "iterations": int(reg.GetOptimizerIteration()),
        "stop_condition": reg.GetOptimizerStopConditionDescription(),
    }


def qc_preview(anatomy, mask, template, normalized, destination):
    """Five slices across each brain axis, plus normalized central slices."""
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    low, high = np.percentile(anatomy[mask], [1, 99])
    for axis in range(3):
        occupied = np.flatnonzero(mask.any(axis=tuple(i for i in range(3) if i != axis)))
        indices = np.linspace(occupied[0], occupied[-1], 7)[1:-1].round().astype(int)
        for view, index in zip(axes[axis], indices):
            plane = np.take(anatomy, index, axis=axis).T
            outline = np.take(mask, index, axis=axis).T
            atlas = np.take(template, index, axis=axis).T
            # Account for physical aspect ratio in sagittal and axial views.
            remaining = [i for i in range(3) if i != axis]
            aspect = SPACING[remaining[1]] / SPACING[remaining[0]]
            view.imshow(plane, origin="lower", cmap="gray", vmin=low, vmax=high, aspect=aspect)
            level = 0.15 * template.max()
            if atlas.min() < level < atlas.max():
                view.contour(atlas, levels=[level], colors="cyan", linewidths=0.6)
            if outline.any() and not outline.all():
                view.contour(outline, levels=[0.5], colors="orange", linewidths=0.8)
            view.set_title(f"{('Sagittal', 'Coronal', 'Axial')[axis]} {index}", fontsize=9)
            view.axis("off")
    for axis, view in enumerate(axes[3, :3]):
        view.imshow(np.take(normalized, normalized.shape[axis] // 2, axis=axis).T,
                    origin="lower", cmap="gray", vmin=-3, vmax=3)
        view.set_title("Final normalized image", fontsize=9)
    for view in axes[3]:
        view.axis("off")
    fig.suptitle("Orange: subject mask | Cyan: template outline | Visual review required")
    fig.tight_layout()
    try:
        fig.savefig(destination, bbox_inches="tight", dpi=120)
    finally:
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
    native_mask = sitk.GetArrayViewFromImage(mask)
    if not native_mask.any():
        raise ValueError("empty native brain mask")
    native_volume = float(np.count_nonzero(native_mask) * np.prod(image.GetSpacing()))
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([40, 30, 20])
    correction_mask = mask & sitk.Cast(image > 0, sitk.sitkUInt8)
    shrunk_mask = sitk.Shrink(correction_mask, [2] * 3)
    if not sitk.GetArrayViewFromImage(shrunk_mask).any():
        raise ValueError("no positive brain intensities available for N4")
    corrector.Execute(sitk.Shrink(image, [2] * 3), shrunk_mask)
    corrected = sitk.Cast(image / sitk.Exp(corrector.GetLogBiasFieldAsImage(image)),
                          sitk.sitkFloat32)

    if not np.isfinite(sitk.GetArrayViewFromImage(corrected)).all():
        raise ValueError("non-finite intensities after N4 correction")
    transform, registration = rigid_alignment(fixed, sitk.Mask(corrected, mask))
    # Low-pass before downsampling; use nearest-neighbor for the binary labels.
    aligned = sitk.Resample(sitk.SmoothingRecursiveGaussian(corrected, 0.7),
                            fixed, transform, sitk.sitkLinear)
    aligned_mask = sitk.Resample(mask, fixed, transform, sitk.sitkNearestNeighbor)
    values = sitk.GetArrayFromImage(aligned)
    inside = sitk.GetArrayFromImage(aligned_mask).astype(bool)
    if not inside.any():
        raise ValueError("empty aligned brain mask")
    brain = values[inside]
    mean, std = float(brain.mean(dtype=np.float64)), float(brain.std(dtype=np.float64))
    if not np.isfinite(brain).all() or std <= 1e-6 * max(1.0, abs(mean)):
        raise ValueError("invalid brain intensities after alignment")
    normalized = np.zeros_like(values)
    normalized[inside] = (brain - mean) / std
    if not np.isfinite(normalized).all():
        raise ValueError("non-finite normalized image")
    output = sitk.GetImageFromArray(normalized)
    output.CopyInformation(fixed)
    sitk.WriteImage(output, str(result / "t1.nii.gz"))
    sitk.WriteImage(aligned_mask, str(result / "mask.nii.gz"))
    # Resampling transforms map fixed/reference coordinates to moving/native ones.
    sitk.WriteTransform(transform, str(result / "registration.tfm"))
    atlas = sitk.GetArrayFromImage(fixed)
    # SITK arrays are k,j,i; display and model-facing NIfTI use i,j,k.
    qc_preview(values.T, inside.T, atlas.T, normalized.T, result / "qc.png")
    template_mask = atlas > 0.15 * atlas.max()
    touches_edge = any(np.take(inside, [0, -1], axis=i).any() for i in range(3))
    output_volume = float(inside.sum() * np.prod(fixed.GetSpacing()))
    dice = float(2 * (inside & template_mask).sum() / (inside.sum() + template_mask.sum()))
    warnings = []
    if touches_edge:
        warnings.append("brain_mask_touches_grid_boundary")
    if not 0.8 <= output_volume / native_volume <= 1.2:
        warnings.append("large_mask_volume_change_after_resampling")
    if dice < 0.7:
        warnings.append("low_template_outline_overlap")
    stats = {
        "source": source.name,
        "qc_status": "review_required",
        "warnings": warnings,
        "mask_touches_edge": touches_edge,
        "template_mask_dice": dice,
        "native_brain_volume_mm3": native_volume,
        "output_brain_volume_mm3": output_volume,
        "output_to_native_mask_volume_ratio": output_volume / native_volume,
        "brain_mean_before_normalization": mean,
        "brain_std_before_normalization": std,
        "brain_percentiles_before_normalization": np.percentile(brain, [1, 50, 99]).tolist(),
        "brain_mean_after_normalization": float(normalized[inside].mean()),
        "brain_std_after_normalization": float(normalized[inside].std()),
        "registration": registration,
        "transform_direction": "reference_physical_to_native_physical",
        "qc_note": "Warning thresholds are review heuristics, not validated acceptance criteria. "
                   "Volume ratio includes resampling effects; it is not a tissue-retention fraction. "
                   "Template outline overlap does not assess internal anatomical alignment.",
    }
    return stats


def scan_plan(args):
    """List every discovered scan and reject ambiguous participant selection."""
    table = args.participants or args.input / "participants.tsv"
    participants = {}
    if table.is_file():
        with table.open(newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            required = {"participant_id"}
            if args.exclude_ghosting:
                required |= {"T1w", "ghost_NoGhost"}
            if not required <= set(reader.fieldnames or []):
                raise ValueError(f"{table}: missing columns {sorted(required)}")
            for row in reader:
                subject = (row.get("participant_id") or "").strip()
                if not subject or subject in participants:
                    raise ValueError(f"{table}: empty or duplicate participant ID {subject!r}")
                participants[subject] = row
    elif args.participants or args.exclude_ghosting:
        raise ValueError(f"Participant table not found: {table}")

    scans = set()
    for extension in ("nii", "nii.gz"):
        for pattern in (f"sub-*_T1w.{extension}", f"sub-*/anat/*_T1w.{extension}",
                        f"sub-*/ses-*/anat/*_T1w.{extension}"):
            scans.update(args.input.glob(pattern))
    rows = []
    for source in sorted(scans):
        tokens = dict(token.split("-", 1) for token in source.name.split("_")[:-1] if "-" in token)
        if "space" in tokens or "desc" in tokens:
            raise ValueError(f"Expected raw scans, found a derivative: {source}")
        if not tokens.get("sub"):
            raise ValueError(f"Missing participant ID in scan filename: {source}")
        subject = "sub-" + tokens["sub"]
        # The directory and filename must agree on participant identity.
        parents = [p.name for p in source.relative_to(args.input).parents if p.name.startswith("sub-")]
        if parents and any(parent != subject for parent in parents):
            raise ValueError(f"Participant directory/filename mismatch: {source}")
        sessions = [p.name for p in source.relative_to(args.input).parents if p.name.startswith("ses-")]
        if any(session != "ses-" + tokens.get("ses", "") for session in sessions):
            raise ValueError(f"Session directory/filename mismatch: {source}")
        if participants and subject not in participants:
            raise ValueError(f"{subject} is absent from {table}")
        participant = participants.get(subject, {})
        reason = ""
        if args.session and tokens.get("ses", "") != args.session:
            reason = "session_not_selected"
        elif args.run and tokens.get("run", "") != args.run:
            reason = "run_not_selected"
        elif args.exclude_ghosting:
            if participant.get("T1w") != "1":
                reason = "T1w_unavailable_in_participant_table"
            elif participant.get("ghost_NoGhost") != "No_ghost":
                reason = "ghosting_or_unknown_quality_flag"
        row = dict.fromkeys(MANIFEST_FIELDS, "")
        row.update(dataset=args.dataset, participant_id=subject,
                   session_id=tokens.get("ses", ""), run_id=tokens.get("run", ""),
                   source_path=str(source.resolve()),
                   processed_path=str(args.output / subject / "t1.nii.gz"),
                   diagnosis=participant.get("diagnosis", ""),
                   processing_status="excluded" if reason else "pending",
                   exclusion_reason=reason, qc_status="not_processed")
        rows.append(row)
    selected = [r for r in rows if r["processing_status"] == "pending"]
    counts = Counter(r["participant_id"] for r in selected)
    duplicates = sorted(subject for subject, count in counts.items() if count > 1)
    if duplicates:
        raise ValueError("Multiple eligible scans for " + ", ".join(duplicates) +
                         ". Select --session/--run, or provide a flat folder with one chosen scan per person.")
    if args.limit:
        for row in selected[args.limit:]:
            row.update(processing_status="excluded", exclusion_reason="pilot_limit")
    if not any(r["processing_status"] == "pending" for r in rows):
        raise ValueError("No eligible raw T1 scans found")
    return rows


def image_fingerprint(image):
    digest = hashlib.sha256(sitk.GetArrayFromImage(image).tobytes())
    # NIfTI affines round to float32 on disk; ignore sub-micron metadata rounding.
    geometry = [image.GetSize(), *[
        [round(value, 4) or 0.0 for value in values]
        for values in (image.GetSpacing(), image.GetOrigin(), image.GetDirection())]]
    digest.update(json.dumps(geometry).encode())
    return digest.hexdigest()


def run(args, rows):
    load_libraries()
    torch.set_num_threads(args.threads)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(args.threads)
    packages = {name: metadata.version(name) for name in
                ("deepbet", "nibabel", "nilearn", "SimpleITK", "numpy", "matplotlib", "torch")}
    with TemporaryDirectory() as template_dir:
        fixed = reference_grid(Path(template_dir))
    for row in rows:
        if row["processing_status"] == "pending":
            row["source_sha256"] = file_hash(row["source_path"])
    config = {
        "schema_version": 1, "script_sha256": file_hash(Path(__file__)),
        "dataset": args.dataset, "input_root": str(args.input),
        "participant_table_sha256": file_hash(args.participants or args.input / "participants.tsv")
            if (args.participants or args.input / "participants.tsv").is_file() else None,
        "template": "Nilearn bundled skull-stripped ICBM152 2009a",
        "reference_sha256": image_fingerprint(fixed),
        "shape_ijk": SHAPE, "spacing_mm": SPACING, "orientation": "RAS",
        "registration": "rigid Euler3D; fixed/reference to moving/native physical coordinates",
        "n4_iterations": [40, 30, 20], "smoothing_sigma_mm": 0.7,
        "normalization": "per-scan brain-mask z-score; background zero",
        "qc_warning_thresholds": {"dice_below": 0.7, "volume_ratio_outside": [0.8, 1.2]},
        "threads": args.threads, "random_seed": 42, "packages": packages,
        "selection": {"session": args.session, "run": args.run, "limit": args.limit,
                      "exclude_ghosting": args.exclude_ghosting},
        "scan_inventory": [{k: row[k] for k in ("source_path", "source_sha256", "exclusion_reason")}
                           for row in rows],
    }
    config = json.loads(json.dumps(config))  # Normalize tuples before cache comparison.
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config_path = args.output / "run_config.json"
    reference_path = args.output / "reference.nii.gz"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Output was created with different settings, inputs, or software. "
                             "Use a new output directory.")
        if not reference_path.is_file() or image_fingerprint(
            sitk.ReadImage(str(reference_path), sitk.sitkFloat32)
        ) != config["reference_sha256"]:
            raise ValueError("Saved reference is missing or changed; use a new output directory")
    else:
        leftovers = [p for p in args.output.iterdir() if p.name != ".preprocess.lock"]
        if leftovers:
            raise ValueError("Output contains unversioned results; use a new output directory")
        sitk.WriteImage(fixed, str(reference_path))
        write_json(config_path, config)

    # Validate all existing results before updating the manifest or processing scans.
    cached = {}
    for row in rows:
        if row["processing_status"] == "pending":
            cached[row["participant_id"]] = check_cache(
                args.output / row["participant_id"], row["source_sha256"], config_hash)
    manifest_path = args.output / "manifest.csv"
    write_manifest(manifest_path, rows)
    extractor = None
    failures = 0
    selected = [r for r in rows if r["processing_status"] == "pending"]
    for index, row in enumerate(selected, 1):
        source = Path(row["source_path"])
        destination = args.output / row["participant_id"]
        print(f"[{index}/{len(selected)}] {source.name}", flush=True)
        try:
            stats = cached[row["participant_id"]]
            if stats is None:
                if extractor is None:
                    extractor = BrainExtraction(no_gpu=True)
                with TemporaryDirectory(dir=args.output) as tmp:
                    work = Path(tmp)
                    result = work / "finished"
                    result.mkdir()
                    stats = preprocess(source, fixed, extractor, work, result)
                    if file_hash(source) != row["source_sha256"]:
                        raise ValueError("Source changed during processing")
                    stats.update(source_sha256=row["source_sha256"], config_sha256=config_hash)
                    stats["artifact_sha256"] = {
                        name: file_hash(result / name) for name in ARTIFACTS if name != "qc.json"}
                    write_json(result / "qc.json", stats)
                    result.rename(destination)
            row.update(processing_status="complete", qc_status=stats["qc_status"],
                       warnings=";".join(stats["warnings"]))
            if stats["warnings"]:
                print(f"Review {destination}: {row['warnings']}", file=sys.stderr)
        except Exception as exc:
            failures += 1
            row.update(processing_status="failed", qc_status="not_processed", error=str(exc))
            print(f"{source.name}: {exc}", file=sys.stderr, flush=True)
        write_manifest(manifest_path, rows)
    print("Processing counts:", dict(Counter(r["processing_status"] for r in rows)), flush=True)
    print("Completed diagnosis counts:", dict(Counter(
        r["diagnosis"] or "unlabeled" for r in rows if r["processing_status"] == "complete")), flush=True)
    print(f"Manifest: {manifest_path}. Completed scans still require visual QC.", flush=True)
    return int(failures > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="flat raw-scan folder or raw BIDS root")
    parser.add_argument("output", type=Path, help="new, separate output directory for this cohort/run")
    parser.add_argument("--dataset", help="cohort name recorded in the manifest; defaults to input folder name")
    parser.add_argument("--participants", type=Path, help="participant TSV for flat scan folders")
    parser.add_argument("--session", help="explicit BIDS session value, e.g. 01")
    parser.add_argument("--run", help="explicit BIDS run value, e.g. 1")
    parser.add_argument("--limit", type=int, help="pilot run: first N eligible participants")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--exclude-ghosting", action="store_true", help="apply UCLA T1w and ghosting flags")
    parser.add_argument("--dry-run", action="store_true", help="print scan-selection CSV without loading MRI tools or writing files")
    args = parser.parse_args()
    args.input, args.output = args.input.resolve(), args.output.resolve()
    if args.participants:
        args.participants = args.participants.resolve()
    args.dataset = args.dataset or args.input.name
    try:
        if not args.input.is_dir():
            raise ValueError("Input must be an existing directory")
        if args.input == args.output or args.output in args.input.parents:
            raise ValueError("Output must not equal or contain the input directory")
        if args.threads < 1 or (args.limit is not None and args.limit < 1):
            raise ValueError("Threads and limit must be positive")
        rows = scan_plan(args)
        if args.dry_run:
            writer = csv.DictWriter(sys.stdout, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            return 0
        args.output.mkdir(parents=True, exist_ok=True)
        # Prevent two jobs from changing the same output and manifest simultaneously.
        import fcntl
        with (args.output / ".preprocess.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("Another preprocessing job is using this output directory")
            return run(args, rows)
    except (ValueError, OSError, ImportError, metadata.PackageNotFoundError) as exc:
        parser.exit(1, f"Preprocessing stopped: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
