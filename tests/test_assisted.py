import numpy as np
import pytest

from brainseg import IGNORE
from brainseg.cli import main

nib = pytest.importorskip('nibabel')


def test_fill_tracks_origin_and_preserves_unresolved_tissue():
    from brainseg.assisted import fill

    optical = np.array([0, 0, 0, 1, 2, 3, IGNORE, 0], dtype=np.uint8)
    mri = np.array([0, 1, IGNORE, 2, 1, 1, 3, 3], dtype=np.uint8)
    floor = np.array([False] * 4 + [True] + [False] * 3)
    tissue, source = fill(optical, mri, floor)
    assert tissue.tolist() == [0, 1, IGNORE, 1, 1, 3, 3, 3]
    assert source.tolist() == [0, 2, IGNORE, 1, 2, 1, 2, 2]


@pytest.mark.parametrize('x_sign', [-1, 1])
def test_inverse_warp_in_fsl_mm_with_padded_labels(tmp_path, x_sign):
    from brainseg.assisted import project

    affine = np.diag([2.0 * x_sign, 1.0, 1.0, 1.0])
    shape = (10, 8, 9)

    def image(a, matrix=affine):
        return nib.Nifti1Image(a, matrix)

    field = np.zeros((*shape, 3), np.float32)
    field[..., 0] = 2  # one x voxel in FSL mm; sign depends on the voxel handedness
    warp = image(field)
    warp.header.set_intent(2006)
    deck = image(np.zeros(shape, np.float32))
    labels = np.zeros((6, 7, 9), np.uint8)
    labels[2, 3, 4] = 3
    section_affine = affine.copy()
    section_affine[1, 3] = 4
    section = image(np.zeros((10, 1, 9), np.float32), section_affine)
    mapped, _ = project(section, deck, warp, image(labels), deck, (1, 1, 0))
    np.testing.assert_array_equal(np.argwhere(mapped), [[3 - x_sign, 0, 4]])
    with pytest.raises(ValueError, match='offset'):
        project(section, deck, warp, image(labels), deck, None)


def test_assisted_cli_preserves_section_geometry(tmp_path):
    affine = np.diag([1.0, 0.055, 0.055, 1.0])

    def save(name, data, matrix=affine):
        path = tmp_path / (name + '.nii.gz')
        image = nib.Nifti1Image(data, matrix)
        if name == 'warp':
            image.header.set_intent(2006)
        nib.save(image, path)
        return str(path)

    section_affine = affine.copy()
    section_affine[0, 3] = 1
    section = save('section', np.full((1, 6, 7), 32.5, np.float32), section_affine)
    shape = (3, 6, 7)
    registered = save('registered', np.full(shape, 32.5, np.float32))
    warp = save('warp', np.zeros((*shape, 3), np.float32))
    labels = save('labels', np.full(shape, 2, np.uint8))
    out = tmp_path / 'out'
    args = [
        'assist-section',
        '--reflectivity',
        section,
        '--retardance',
        section,
        '--floor',
        '32.5',
        '--deck',
        registered,
        '--registered-ref',
        registered,
        '--warp',
        warp,
        '--mri-labels',
        labels,
        '--output',
        str(out),
    ]
    main(args)
    for filename in ['tissue', 'source']:
        result = nib.load(out / (filename + '.nii.gz'))
        np.testing.assert_array_equal(result.get_fdata(), np.full((1, 6, 7), 2))
        np.testing.assert_allclose(result.affine, section_affine)
        assert result.get_data_dtype() == np.uint8
    agreement = nib.load(out / 'shift_agreement.nii.gz').get_fdata()
    conservative = nib.load(out / 'conservative_tissue.nii.gz').get_fdata()
    assert np.all(agreement[:, 2:4, 2:5] == 6)
    assert agreement[0, 0, 0] < 6
    np.testing.assert_array_equal(conservative, np.where(agreement == 6, 2, IGNORE))
    with pytest.raises(FileExistsError):
        main(args)


def test_shift_counts_use_all_three_mri_axes_and_treat_outside_as_background():
    from brainseg.assisted import shifted_agreement

    labels = np.ones((7, 7, 7), dtype=np.uint8)
    labels[3, 3, 2] = IGNORE
    labels[3, 4, 3] = 2
    labels[4, 3, 3] = 0
    # The first point has three disagreements, the second has none, and
    # the third touches three outside faces of the MRI volume.
    coords = np.array([[3, 3, 3], [1, 1, 1], [0, 0, 0]], dtype=float).T
    assert shifted_agreement(labels, coords, np.array([1, 1, 1])).tolist() == [3, 6, 3]


def test_nonconverging_inverse_warp_discards_in_grid_sample():
    from brainseg.assisted import project

    # A steep positive y displacement oscillates across the root. The deck
    # center stays fixed while the adjacent pixel ends at an in-grid position.
    shape = (3, 9, 3)
    field = np.zeros((*shape, 3), np.float32)
    field[..., 1] = np.clip(3 * (np.arange(9) - 4), -2, 2)[None, :, None]
    warp = nib.Nifti1Image(field, np.eye(4))
    warp.header.set_intent(2006)
    deck = nib.Nifti1Image(np.ones(shape, np.float32), np.eye(4))
    labels = nib.Nifti1Image(np.ones(shape, np.uint8), np.eye(4))
    section = nib.Nifti1Image(np.ones((1, 9, 3), np.float32), np.eye(4))
    mapped, check = project(section, deck, warp, labels, deck, None)
    assert mapped[0, 4, 1] == 1
    assert mapped[0, 5, 1] == 0
    assert np.isnan(check[0, 5, 1])


def test_native_subject_floor_masks_below_and_at_cutoff(tmp_path, monkeypatch):
    from brainseg import assisted

    def save(name, data):
        path = tmp_path / (name + '.nii')
        img = nib.Nifti1Image(data, np.eye(4))
        if name == 'warp':
            img.header.set_intent(2006)
        nib.save(img, path)
        return path

    ref = np.broadcast_to(np.array([32, 32.5, 33], np.float32), (1, 3, 3))
    section = save('section', ref)
    shape = (3, 3, 3)
    deck = save('deck', np.ones(shape, np.float32))
    warp = save('warp', np.zeros((*shape, 3), np.float32))
    labels = save('labels', np.full(shape, 2, np.uint8))
    monkeypatch.setattr(assisted, 'segment', lambda *a, **kw: np.ones((3, 3), np.uint8))
    for name, override, expected in [('default', None, [2, 2, 1]), ('override', 32, [2, 1, 1])]:
        out = tmp_path / name
        assisted.run(section, section, deck, warp, labels, deck, out, subject='Vlad', floor=override)
        source = np.asarray(nib.load(out / 'source.nii.gz').dataobj)
        assert source[0, 1].tolist() == expected
