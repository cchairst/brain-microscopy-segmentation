# Brain Microscopy Tissue Segmentation

Develop and compare tissue segmentation methods for nonhuman primate brain microscopy, starting with polarization-sensitive optical coherence tomography (PS-OCT). This repository provides runnable **2D starter baselines, 3D Atropos pilots, and evaluation**, following the supplied project brief. LSFM and full-resolution Zarr are planned extensions.

**Status:** Moe and Vlad both have a reproducible section 110 segmentation. The native-section workflow estimates tissue from PS-OCT, fills eligible gaps from registered ex vivo MRI, and records the source of each pixel. See [MRI-assisted section segmentation](docs/assisted_sections.md) for commands and verified output counts. Optical-only benchmarking and the U-Net experiments are described in [Methods](docs/methods.md).

## Quick start

Python 3.10 or later:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"        # add ,mri for ANTs Atropos and MRI labels, ,unet for the U-Net (PyTorch)
pytest
brainseg demo --output outputs/synthetic_demo
```

The demo creates six independent synthetic brain-like sections, trains both methods on three samples, and evaluates two held-out samples. The fourth sample is reserved for validation. Output masks use integer class IDs; `report.json` contains section, sample, and pooled scores. High scores on this easy synthetic example are software checks, not evidence of microscopy performance.

Data exploration: `notebooks/01_explore_contrasts.ipynb` compares the four contrasts on raw and registered sections from Moe and Vlad (findings in [docs/data_notes.md](docs/data_notes.md)). Run `nbstripout --install` once after installing so notebook outputs, which are images of lab data, are never committed.

## Commands

| Command | What it does |
| --- | --- |
| `brainseg train` | Train the k-means or random forest baseline on a manifest's train rows |
| `brainseg predict` | Predict a manifest split and score it against reference masks |
| `brainseg segment` | Unsupervised classical segmentation (Otsu, GMM or k-means) of a manifest split, scored where masks exist |
| `brainseg build-dataset` | Training set for a PS-OCT-only model from one brain's slide deck: optical plus shift-stable MRI labels |
| `brainseg compare` | Collect runs into one CSV of per-brain means with 95% bootstrap intervals |
| `brainseg assist-section` | Produce a native PS-OCT tissue mask and optical/MRI source map |
| `brainseg assist-volume` | Produce whole-brain maps with optical and MRI label provenance |
| `brainseg demo` | Synthetic end-to-end software check |
| `brainseg atropos` | ANTs Atropos intensity classes on a 2D section or 3D NIfTI (needs `.[mri]`) |
| `brainseg vlad-pilot` | Single- vs three-contrast 3D Atropos on MRI-aligned Vlad volumes (needs `.[mri]`) |

Run `brainseg <command> --help` for options.

## Layout

```
src/brainseg/
  io.py            read images, masks and manifests; file hashes
  preprocess.py    percentile clipping and scaling
  metrics.py       Dice, IoU, precision, recall from a confusion matrix; HD95
  compare.py       collect reports into one table with bootstrap intervals
  dataset.py       training sets from slide decks: optical and shift-stable MRI labels
  benchmark.py     predict + score a manifest split; synthetic demo
  methods/
    baselines.py   k-means and random forest pixel classifiers
    classical.py   unsupervised Otsu/GMM/k-means segmentation with morphological cleanup
    atropos.py     ANTs Atropos on one section or volume
  vlad_pilot.py    Vlad 3D Atropos pilot
  cli.py           brainseg command
tests/
docs/
  methods.md       methods, benchmark outputs, research phases
  data.md          source inventory, labels and annotations, using real data
  vlad_pilot.md    Vlad pilot results
  data_notes.md    file layout, value quirks and artifacts found while exploring
notebooks/         exploration and figures; import from brainseg
```

## Labels

| ID | Meaning |
| --- | --- |
| 0 | Background: everything outside the tissue, including the gel in the sulci and around the brain |
| 1 | Gray matter |
| 2 | White matter |
| 3 | Fluid: the ventricles |
| 4 | Damage: tears, folds and missing tissue |
| 255 | Unannotated or uncertain pixels |

Gel in the sulci and around the brain is background; blood vessels and tile seams take the label of the surrounding tissue.

Details, annotation rules and the deferred dark-tissue review are in [docs/data.md](docs/data.md).

## Documentation

- [Methods](docs/methods.md), [data and labels](docs/data.md), [Vlad pilot](docs/vlad_pilot.md), [data notes](docs/data_notes.md)
- [Brainlife project access and data organization](https://brainlife.io/docs/user/project/)
- [SciPy MATLAB reader](https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.loadmat.html)
- [MiniBatchKMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.MiniBatchKMeans.html)
- [RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)

No research images, private source brief, or access credentials are included. No open-source license is selected.
