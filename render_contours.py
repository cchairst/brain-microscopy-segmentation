"""Render Moe and Vlad Otsu contours on PS-OCT reflectivity.

Example (from the repository root, with matplotlib installed for contourpy):
    python render_contours.py PATH_TO_EXTRACTED_PILOT

Writes outputs/contours/BCM_contours.png (one middle section per animal) and
outputs/contours/BCM_contours.zip (every section, plus this script and a README).
"""

import argparse
import gzip
import struct
import zipfile
from pathlib import Path

import contourpy
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import affine_transform

from contour_style import GREEN, RED, load_font

SCALE = 4
EXPECTED_SECTIONS = 370
README = (
    'Otsu predictions on PS-OCT reflectivity. Green traces gray or white tissue against other labels. '
    'Red traces shared gray/white edges. All sections, zero-based, on the previous MRI-grid pilot. '
    'Some peripheral sections contain little or no tissue. The grayscale window uses positive reflectivity '
    'percentiles 1 and 99 per animal. For reproduction, run python render_contours.py PATH_TO_EXTRACTED_PILOT.'
)


def load(path):
    """Read a gzipped NIfTI-1 volume and its sform affine without nibabel."""
    raw = gzip.open(path, 'rb').read()
    shape = struct.unpack_from('<3h', raw, 42)
    dtype = {2: 'u1', 16: '<f4'}[struct.unpack_from('<h', raw, 70)[0]]
    offset, slope, inter = struct.unpack_from('<3f', raw, 108)
    # A slope of 0 or NaN means "no scaling" in NIfTI-1, the same as slope 1, intercept 0.
    unscaled = (slope in (0, 1) or np.isnan(slope)) and (inter == 0 or np.isnan(inter))
    if not unscaled:
        raise ValueError(f'{path} has intensity scaling ({slope}, {inter}); this reader does not apply it.')
    affine = np.eye(4)
    affine[:3] = np.frombuffer(raw, '<f4', 12, 280).reshape(3, 4)
    return np.frombuffer(raw, dtype, offset=int(offset)).reshape(shape, order='F'), affine


def render(a, m, window):
    gray = np.uint8(255 * np.clip((a - window[0]) / (window[1] - window[0]), 0, 1))
    size = (m.shape[1] * SCALE, m.shape[0] * SCALE)
    im = Image.fromarray(gray).resize(size, Image.Resampling.BILINEAR).convert('RGB')
    draw = ImageDraw.Draw(im)
    tissue = np.isin(m, [1, 2])
    for line in contourpy.contour_generator(z=tissue.astype(float)).lines(0.5):
        draw.line([tuple(p) for p in (line + 0.5) * SCALE], fill=GREEN, width=2)
    for axis in [0, 1]:
        u, v = (m[:-1], m[1:]) if axis == 0 else (m[:, :-1], m[:, 1:])
        for y, x in np.argwhere(((u == 1) & (v == 2)) | ((u == 2) & (v == 1))):
            if axis == 0:
                pt = (x * SCALE, (y + 1) * SCALE, (x + 1) * SCALE, (y + 1) * SCALE)
            else:
                pt = ((x + 1) * SCALE, y * SCALE, (x + 1) * SCALE, (y + 1) * SCALE)
            draw.line(pt, fill=RED, width=2)
    return im


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('pilot', type=Path, help='Extracted BCM_UNet_cross_animal directory')
    parser.add_argument('--output', type=Path, default=Path('outputs/contours'))
    args = parser.parse_args()
    root, out = args.pilot, args.output
    out.mkdir(parents=True, exist_ok=True)
    preview = Image.new('RGB', (1472, 530), '#141414')
    draw = ImageDraw.Draw(preview)
    font = load_font(22)
    with zipfile.ZipFile(out / 'BCM_contours.zip', 'w') as archive:
        for name, axis, left in [('Moe', 1, 8), ('Vlad', 0, 660)]:
            m, ma = load(root / 'results' / name / 'Otsu.nii.gz')
            a, aa = load(root / 'inputs' / name / 'Ref.nii.gz')
            _, ra = load(root / 'inputs' / f'{name}_MRI_reference.nii.gz')
            if name == 'Moe':
                # Moe's Ref.nii.gz is larger than the MRI reference grid; this crop is the part that grid covers.
                a = a[90:250, 70:270]
            elif not np.allclose(aa, ra):
                raise ValueError('Vlad reflectivity and MRI reference affines differ.')
            tr = np.linalg.solve(ra, ma)
            a = affine_transform(a, tr[:3, :3], tr[:3, 3], output_shape=m.shape, order=0)
            window = np.percentile(a[a > 0], [1, 99])

            def section(vol, i):
                return np.flipud(vol.take(i, axis=axis).T)

            for i in range(m.shape[axis]):
                im = render(section(a, i), section(m, i), window)
                with archive.open(f'{name}/{name}_{i:03}.png', 'w') as f:
                    im.save(f, format='PNG')
                if i == m.shape[axis] // 2:
                    preview.paste(im, (left, 38))
                    draw.text((left, 5), f'{name}  ·  Section {i}', font=font, fill='white')
        archive.write(__file__, 'render_contours.py')
        archive.write(Path(__file__).with_name('contour_style.py'), 'contour_style.py')
        archive.writestr('README.txt', README)
    draw.text((15, 487), 'Green   Tissue boundary', font=font, fill=GREEN)
    draw.text((380, 487), 'Red   Gray–white interface', font=font, fill=RED)
    preview.save(out / 'BCM_contours.png')
    with zipfile.ZipFile(out / 'BCM_contours.zip') as z:
        count = sum(x.endswith('.png') for x in z.namelist())
        if z.testzip() is not None or count != EXPECTED_SECTIONS:
            raise RuntimeError(f'Expected {EXPECTED_SECTIONS} section images in a valid archive, found {count}.')


if __name__ == '__main__':
    main()
