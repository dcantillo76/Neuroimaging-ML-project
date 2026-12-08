"""Preprocess structural MRI volumes or 2D tumor images from a dataset directory or archive."""

import argparse
from pathlib import Path
from shutil import copyfileobj
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import nibabel as nib
from nibabel.processing import conform
from PIL import Image, ImageOps


def preprocess_scan(path, output_path):
    image = nib.squeeze_image(nib.load(path))
    image = nib.as_closest_canonical(image)
    shape = (176, 256, 256)
    spacing = (1.0, 1.0, 1.0)
    if image.shape != shape or image.header.get_zooms() != spacing:
        image = conform(image, out_shape=shape, voxel_size=spacing, orientation='RAS',
                        order=1, out_class=nib.Nifti1Image)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, output_path)


def preprocess_image(source, output_path, size):
    with Image.open(source) as image:
        gray = ImageOps.exif_transpose(image).convert('L')
        padded = ImageOps.pad(gray, (size, size), method=Image.Resampling.BILINEAR, color=0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    padded.save(output_path)


IMAGE_TYPES = ('.jpg', '.jpeg', '.png')
OASIS_PAIR = ('_anon_111_t88_gfc.hdr', '_anon_111_t88_gfc.img')


def preprocess_zip(path, output_dir, size):
    with ZipFile(path) as archive:
        for name in archive.namelist():
            member = Path(name)
            if member.suffix.lower() in IMAGE_TYPES:
                if member.is_absolute() or '..' in member.parts:
                    raise ValueError(f'Invalid archive path: {name}')
                with archive.open(name) as source:
                    preprocess_image(source, output_dir / (name + '.png'), size)


def preprocess_oasis(path, output_dir):
    # OASIS discs also contain masks and repeat scans. Use the averaged baseline pair.
    with TemporaryDirectory() as temp, tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            name = Path(member.name).name
            if member.isfile() and '_MR1_' in name and name.endswith(OASIS_PAIR):
                with archive.extractfile(member) as source, (Path(temp) / name).open('wb') as dest:
                    copyfileobj(source, dest)
        for header in sorted(Path(temp).glob('*.hdr')):
            preprocess_scan(header, output_dir / header.with_suffix('.nii.gz').name)


def preprocess(input_path, output_dir=None, size=224):
    input_path = Path(input_path).resolve(strict=True)
    if output_dir is None:
        dataset = input_path.name if input_path.is_dir() else input_path.name.split('.')[0]
        output_dir = Path(__file__).resolve().parent / 'data/preprocessed/v3' / dataset
    output_dir = Path(output_dir).resolve()
    if output_dir.is_relative_to(input_path) or input_path.is_relative_to(output_dir):
        raise ValueError('Choose a separate output directory.')
    if size < 1:
        raise ValueError('Image size must be positive.')

    base = input_path if input_path.is_dir() else input_path.parent
    paths = sorted(input_path.rglob('*')) if input_path.is_dir() else [input_path]
    for path in paths:
        if not path.is_file():
            continue
        target = output_dir / path.relative_to(base)
        if path.name.lower().endswith(('.nii.gz', '.nii')):
            preprocess_scan(path, target)
        elif path.suffix.lower() == '.hdr':
            # Also accept a directory of already extracted Analyze pairs.
            if 'OAS1_' in path.name and '_mpr' in path.name and not (
                '_MR1_' in path.name and path.name.endswith(OASIS_PAIR)
            ):
                continue
            preprocess_scan(path, target.with_suffix('.nii.gz'))
        elif path.suffix.lower() in IMAGE_TYPES:
            preprocess_image(path, target.with_name(target.name + '.png'), size)
        elif path.suffix.lower() == '.zip':
            preprocess_zip(path, output_dir if path == input_path else target.with_suffix(''), size)
        elif path.name.startswith('oasis_cross-sectional_disc') and path.name.endswith('.tar.gz'):
            disc_dir = output_dir if path == input_path else target.with_suffix('').with_suffix('')
            preprocess_oasis(path, disc_dir)
        elif path == input_path:
            raise ValueError(f'Unsupported input: {path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_path', type=Path)
    parser.add_argument('output_dir', type=Path, nargs='?')
    parser.add_argument('--size', type=int, default=224, help='2D image side in pixels (default: 224)')
    args = parser.parse_args()
    preprocess(args.input_path, args.output_dir, args.size)
