import argparse
from pathlib import Path

import nibabel as nib
from nibabel.processing import conform


def load_scan(path):
    return nib.load(path)

# The UCLA data is ordered with x going from left to right,
# while the AOMIC and HCP have x going from right to left.
# This flips them to match.
def orient_to_ras(image):
    return nib.as_closest_canonical(image)

# The sizes of our datasets are:
#   UCLA:  176 x 256 x 256
#   AOMIC: 160 x 256 x 256
#   HCP:   256 x 320 x 320
#
# We are resizing to match the UCLA data, considering AOMIC
# would fit in it, and our main goal is to train on UCLA
# data.
def resample_scan(image):
    shape = (176, 256, 256)
    spacing = (1.0, 1.0, 1.0)
    if image.shape == shape and image.header.get_zooms() == spacing:
        return image
    return conform(image, out_shape=shape, voxel_size=spacing, orientation='RAS', order=1)


def save_scan(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, path)


def preprocess(input_dir, output_dir=None):
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent / 'data/preprocessed/v2' / input_dir.resolve().name
    if output_dir.resolve().is_relative_to(input_dir.resolve()):
        raise ValueError('Choose an output directory outside the input directory.')
    for path in sorted(input_dir.rglob('*_T1w.nii*')):
        if path.name.endswith(('.nii', '.nii.gz')):
            image = load_scan(path)
            image = orient_to_ras(image)
            image = resample_scan(image)
            save_scan(image, output_dir / path.relative_to(input_dir))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input_dir', type=Path)
    parser.add_argument('output_dir', type=Path, nargs='?')
    args = parser.parse_args()
    preprocess(args.input_dir, args.output_dir)
