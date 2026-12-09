"""Compare matched PS-OCT contrasts on the original en-face sections.

Example (from the repository root, after installing brainseg and nibabel):
    python render_native_sections.py --section Moe 160 Moe_Ref.nii.gz Moe_Ret.nii.gz \
        --section Vlad 137 Vlad_Ref.nii.gz Vlad_Ret.nii.gz --output BCM_native_contrasts.png

Use paired full-resolution Registration/{Reflectivity,Retardance} section files.
Each row uses its own tissue-window percentiles. Otsu runs at approximately
0.055 mm in-plane, the project's section benchmark scale.
"""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image, ImageColor, ImageDraw
from scipy.ndimage import maximum_filter, minimum_filter

from brainseg.methods.classical import segment
from brainseg.preprocess import percentile_bounds, scale
from contour_style import GREEN, RED, load_font


def matched_sections(ref_path, ret_path):
    ref, ret = (nib.load(path) for path in (ref_path, ret_path))
    if ref.shape != ret.shape or not np.allclose(ref.affine, ret.affine):
        raise ValueError("Reflectivity and retardance must have the same shape and affine.")
    spacing = [step for step, length in zip(ref.header.get_zooms(), ref.shape) if length > 1]
    if len(spacing) != 2 or not np.isclose(*spacing, rtol=0.01):
        raise ValueError("Expected square in-plane pixels.")
    arrays = [image.get_fdata(dtype=np.float32).squeeze().T for image in (ref, ret)]
    if any(a.ndim != 2 for a in arrays):
        raise ValueError("Supply one registered en-face section per channel.")
    return arrays, float(spacing[0])


def section_panel(subject, number, ref_path, ret_path):
    (ref, ret), spacing = matched_sections(ref_path, ret_path)
    stride = max(1, round(0.055 / spacing))
    # Using the same sample centers for both channels preserves correspondence.
    offset = stride // 2
    stack = np.stack([a[offset::stride, offset::stride] for a in (ret, ref)], axis=-1)
    labels = segment(stack, 'otsu', pixel_size=stride * spacing)
    rows = np.minimum(np.arange(ref.shape[0]) // stride, labels.shape[0] - 1)
    cols = np.minimum(np.arange(ref.shape[1]) // stride, labels.shape[1] - 1)
    tissue = np.isin(labels, [1, 2])[np.ix_(rows, cols)]
    width = 540
    height = round(width * ref.shape[0] / ref.shape[1])
    size = (width, height)
    # Map the same tissue outline and gray/white interface to both display panels.
    displayed = Image.fromarray(labels[np.ix_(rows, cols)]).resize(size, Image.Resampling.NEAREST)
    lab = np.asarray(displayed)
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    outer = np.isin(lab, [1, 2]) & ~minimum_filter(np.isin(lab, [1, 2]), footprint=cross)
    interface = (lab == 2) & maximum_filter(lab == 1, footprint=cross)
    panel = Image.new('RGB', (2 * width + 12, 2 * (height + 38) + 70), '#151515')
    draw = ImageDraw.Draw(panel)
    font = load_font(18)
    draw.text((8, 5), f'{subject}  |  Section {number}  |  Optical pixel {spacing * 1000:.2f} µm',
              font=font, fill='white')
    for j, (channel, signal) in enumerate([('Reflectivity', ref), ('Retardance', ret)]):
        valid = tissue & np.isfinite(signal)
        if not valid.any():
            raise ValueError(f'{subject} section {number} has no finite tissue signal.')
        lo, hi = percentile_bounds(signal, valid)
        if not hi > lo:
            raise ValueError(f'{subject} section {number} has no display range for {channel}.')
        gray = np.uint8(255 * np.nan_to_num(scale(signal, lo, hi)))
        small = Image.fromarray(gray).resize(size, Image.Resampling.LANCZOS).convert('RGB')
        overlay = np.array(small)
        overlay[outer] = ImageColor.getrgb(GREEN)
        overlay[interface] = ImageColor.getrgb(RED)
        y = 35 + j * (height + 38)
        for x, view, title in [(0, small, 'Clean'), (width + 12, Image.fromarray(overlay), 'Otsu contours')]:
            draw.text((x + 8, y), f'{channel}   {lo:.3g} to {hi:.3g}   |   {title}', font=font, fill='white')
            panel.paste(view.transpose(Image.Transpose.ROTATE_180), (x, y + 30))
    draw.text((8, panel.height - 31), 'Green: tissue boundary     Red: gray–white interface     Window: tissue P1–P99',
              font=font, fill='white')
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--section', nargs=4, action='append', required=True,
                        metavar=('SUBJECT', 'NUMBER', 'REF_NIFTI', 'RET_NIFTI'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    panels = [section_panel(*section) for section in args.section]
    combined = Image.new('RGB', (max(p.width for p in panels), sum(p.height for p in panels)), '#151515')
    y = 0
    for panel in panels:
        combined.paste(panel, (0, y))
        y += panel.height
    args.output.parent.mkdir(parents=True, exist_ok=True)
    combined.save(args.output)


if __name__ == '__main__':
    main()
