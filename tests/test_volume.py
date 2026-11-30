import json

import numpy as np
import pytest

from brainseg.cli import main

nib = pytest.importorskip('nibabel')


def test_volume_fills_only_stable_mri_and_keeps_all_slices(tmp_path):
    shape = (9, 11, 13)
    mri = np.zeros(shape, np.uint8)
    mri[1:-1, 1:-1, 1:-1] = 1
    mri[4:, 1:-1, 1:-1] = 2
    mri[6, 8, 8] = 255
    affine = np.diag([0.4, 0.4, 0.4, 1])
    for name, values in [('mri', mri), ('ret', np.zeros(shape, np.float32)), ('ref', np.zeros(shape, np.float32))]:
        nib.save(nib.Nifti1Image(values, affine), tmp_path / f'{name}.nii.gz')
    out = tmp_path / 'results'
    args = [
        'assist-volume',
        '--subject',
        'Vlad',
        '--reflectivity',
        str(tmp_path / 'ref.nii.gz'),
        '--retardance',
        str(tmp_path / 'ret.nii.gz'),
        '--mri-labels',
        str(tmp_path / 'mri.nii.gz'),
        '--output',
        str(out),
    ]
    main(args)
    tissue = nib.load(out / 'tissue.nii.gz')
    source = np.asarray(nib.load(out / 'source.nii.gz').dataobj)
    assert tissue.shape == mri.shape and np.allclose(tissue.affine, affine)
    labels = np.asarray(tissue.dataobj)
    assert labels[2, 5, 5] == 1 and labels[6, 5, 5] == 2
    assert labels[3, 5, 5] == labels[4, 5, 5] == labels[6, 8, 8] == 255
    np.testing.assert_array_equal(labels == 0, mri == 0)
    np.testing.assert_array_equal(source == 2, np.isin(labels, [1, 2]))
    assert json.loads((out / 'report.json').read_text())['slices_processed'] == shape[0]
    reason = np.asarray(nib.load(out / 'uncertainty_reason.nii.gz').dataobj)
    np.testing.assert_array_equal(reason > 0, source == 255)
    assert reason[3, 5, 5] == 2 and reason[6, 8, 8] == 1
    assert len((out / 'slice_diagnostics.csv').read_text().splitlines()) == shape[0] + 1
    html = (out / 'viewer.html').read_text()
    assert 'Vlad' in html and 'Sagittal' in html and 'FRAMES' not in html
    with pytest.raises(FileExistsError):
        main(args)
    shifted = affine.copy()
    shifted[1, 3] = 10
    nib.save(nib.Nifti1Image(mri, shifted), tmp_path / 'ret.nii.gz')
    with pytest.raises(ValueError, match='grid'):
        main(args)


def test_uncertainty_reasons_separate_optical_and_mri_decisions():
    from brainseg.volume import uncertainty_reasons

    ref = np.array([32.5, 0, 37, 40, 43, 38, 0])
    ret = np.array([1, 0, 1, 2, 0, 1, 0])
    mri = np.array([255, 2, 255, 1, 1, 1, 0])
    source = np.array([255, 255, 255, 255, 255, 1, 0])
    np.testing.assert_array_equal(uncertainty_reasons(ret, ref, mri, source, 32.5), [1, 2, 3, 4, 2, 0, 0])


def test_priority_requires_half_area_then_ranks_by_fraction():
    from brainseg.volume import slice_diagnostics

    source = np.zeros((3, 1, 10), np.uint8)
    reason = np.zeros_like(source)
    for i, (area, unresolved) in enumerate([(10, 4), (5, 3), (2, 2)]):
        source[i, 0, :area] = 1
        source[i, 0, :unresolved] = 255
        reason[i, 0, :unresolved] = 1
    assert slice_diagnostics(reason, source, 0)[1] == 1


def test_volume_optical_acceptance_rules(monkeypatch):
    from brainseg import volume

    base = np.array([[1, 1, 1, 3, 2]], np.uint8)
    monkeypatch.setattr(volume, 'segment', lambda *args, **kwargs: base)
    ref = np.array([[[32, 32.5, 33, 33, 33]]])
    mri = np.array([[[255, 255, 255, 255, 0]]], np.uint8)
    tissue, source = volume.classify(np.ones_like(ref), ref, mri, 0, (1, 1, 1), 32.5)
    assert tissue.ravel().tolist() == [255, 255, 1, 255, 0]
    assert source.ravel().tolist() == [255, 255, 1, 255, 0]


def test_moe_padded_grid_crop_origin():
    from types import SimpleNamespace

    from brainseg.subjects import SUBJECTS

    grid = SimpleNamespace(shape=(346, 346, 112), affine=np.eye(4))
    labels = SimpleNamespace(shape=(160, 200, 112), affine=np.eye(4))
    assert SUBJECTS['Moe'].grid_offset(grid, labels) == (90, 70, 0)
    assert SUBJECTS['Moe'].grid_offset(labels, labels) == (0, 0, 0)
