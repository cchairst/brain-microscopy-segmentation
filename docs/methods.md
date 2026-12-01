# Methods

## Vlad 3D pilot

The active task follows the supplied `SegmentationProblem(3).docx`: begin with PS-OCT, adapt existing MRI segmentation methods, develop evaluation benchmarks, compare samples later, and extend to LSFM later. The first sample is **Vlad**, as requested.

```bash
pip install -e ".[mri]"
# Put the source files in data/vlad (outside Git):
# Ref_slide_deck_in_MRI.nii.gz
# Cro_slide_deck_in_MRI.nii.gz
# Ret_slide_deck_in_MRI.nii.gz
# nodif_brain_mask.nii.gz
ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=2 OPENBLAS_NUM_THREADS=1 brainseg vlad-pilot --mask data/vlad/nodif_brain_mask.nii.gz --output outputs/vlad_3d_mri_mask
```

Source: CMC - Sarah H / Derivatives / Vlad / PS-OCT / Enface / Registration. The brain mask is in Vlad / MRI / exvivo / proc / data. Native grid: 170 x 200 x 112, approximately 0.4 mm spacing. The default pilot downsamples by two to 85 x 100 x 56 (approximately 0.8 mm), with identical target geometry for all contrasts. The native affine, grid, finite values, and binary mask are checked before processing. The MRI mask is intersected with positive optical reflectivity support; this is a provisional support mask, not ground truth.

Two Gaussian-mixture Atropos runs use the same support and settings: reflectivity alone, then reflectivity + cross-polarization + retardance. Each contrast is clipped at its masked 1st/99th percentiles and scaled equally to 0.1..100.1. This numeric scaling avoids Atropos's absolute covariance-determinant floor on 0..1 multivariate inputs. No noise is added. The script passes seed, likelihood, and diagnostics consistently through the bundled Atropos entry point, because ANTsPy 0.6.3's multivariate wrapper drops optional kwargs. A constant seed is used.

Outputs include 3D class labels, posterior maps, support mask, source hashes, settings, quality flags, and views along three voxel axes. Posterior sums, finite probabilities, label range, and mask consistency are checked at runtime. **Adjusted Rand index compares the two methods' partitions; it is not accuracy.** A dominant-class flag requires review when one class covers more than 80% of the support.

The first MRI-mask pilot produced a dominant class of roughly 82% for both runs. This raises a concrete concern that intensity clustering is capturing broad signal groups rather than clean tissue types. Reference masks and review of native-resolution reflectivity/retardance are required before semantic class mapping or Dice/IoU benchmarking. Exact machine-readable diagnostics belong to each run's `report.json`.

## MRI segmentation tool baseline

`brainseg atropos` (`brainseg.methods.atropos`) applies **ANTs Atropos**, a medical-image finite-mixture segmentation method with Markov random field smoothing, to PS-OCT scalar images. It supports 2D grayscale JPEG/PNG pilots and numeric 2D/3D NIfTI with a reviewed binary foreground mask. It uses no human atlas or pretrained human MRI network.

```bash
pip install -e ".[mri]"
brainseg atropos --image path/to/Slice_110_Ref.jpeg --output outputs/atropos_pilot
# For a numeric NIfTI volume, provide a reviewed mask on the same grid:
brainseg atropos --image path/to/Ref_slide_deck.nii.gz --mask path/to/foreground_mask.nii.gz --output outputs/atropos_volume
```

Outputs include raw class labels, posterior probability volumes, a foreground mask, source hash, settings, class counts, and a 2D preview. **Atropos class IDs represent intensity groups; they are not the semantic tissue IDs used by the benchmark (`brainseg train`/`predict`).** Do not pass these labels into the tissue benchmark until an expert establishes a mapping using training references. Fluid spaces and tears may have similar intensity.

The JPEG pilot is downsampled to a maximum side of 1100 pixels. Its default foreground mask uses a threshold of 20/255, closing, hole filling, and the largest connected component; it is unreviewed and can omit disconnected tissue or include gaps. Supply a reviewed mask for research runs. NIfTI retains physical metadata and requires an explicit mask. No MRI bias-field correction is imposed on optical contrasts.

Real-data pilot: Subject M (Moe), reflectivity section 110, from [the CMC PS-OCT publication](https://brainlife.io/pub/CMC#tab-ps-oct). JPEG input is 11000 x 8500 pixels. Public images were accessible, but the source project required membership. Expert tissue reference masks have not been located, so no real-data Dice/IoU results are reported. This pilot tests transfer of an MRI segmentation algorithm to optical images; its tissue accuracy is unvalidated.

| Method | Input features | Tissue interpretation |
| --- | --- | --- |
| `kmeans` | Normalized scalar intensity | Four intensity clusters mapped by majority class using training annotations only; clusters can map to the same class |
| `rf` | Intensity, Gaussian scales 1 and 3, 5-pixel local mean and standard deviation, smoothed gradient magnitude | Supervised random forest with class balancing |

Intensity is clipped and scaled using each section's 1st/99th percentiles. This is a fixed per-image preprocessing rule; assess whether it removes meaningful across-sample contrast before scientific use. Feature scales are in pixels and require calibration to voxel size. RGB JPEGs may be colorized visualizations: select a scientifically meaningful scalar channel explicitly; do not treat arbitrary color channels as quantitative PS-OCT measurements.

## Classical (unsupervised) segmentation

`brainseg segment` labels each section of a manifest split without training labels and scores it like `brainseg predict` wherever a reference mask exists. List the contrasts in each row's `image` field and point `--retardance` and `--reflectivity` at them (defaults: first and last, e.g. `ret.npy;cro.npy;ref.npy`). Areas are in mm^2 and converted with `--pixel-size` (default 0.055 mm, the 10x downsampled sections; use 0.0055 for full resolution).

```bash
brainseg segment --manifest manifest.csv --split test --method gmm --output outputs/gmm_test
```

1. **Tissue:** Otsu threshold on reflectivity, computed over imaged pixels only (NaN and zero-valued pixels outside the scan are excluded so they cannot drag the threshold into the gel). Most registered slide-deck sections also hold a small group of dim imaged pixels (about 1-9% of them) that the first threshold splits off instead of the gel; when fewer than `--min-gel` (default 0.2) of the imaged pixels fall below it, Otsu is repeated on the pixels above it. On the 40 MRI-benchmark sections the first split left 0-9% below the threshold where it missed the gel and 31-47% where it found it. Tissue islands smaller than `--min-area` (default 0.2 mm^2) are dropped. A section with no imaged pixels or no tissue is all background.
2. **Fluid:** imaged holes enclosed by tissue of at least `--min-fluid-area` (default 1.2 mm^2). Smaller holes, such as vessels, are filled with the surrounding tissue label, matching the labeling rules. Unimaged pixels (NaN, zero) stay background even when enclosed, as in `brainseg predict`.
3. **Gray/white split** inside the tissue, after rescaling each contrast to the tissue's own 1st/99th percentiles: `otsu` thresholds retardance; `gmm` and `kmeans` fit two clusters on the `--features` contrasts (default retardance only; rejected for `otsu`) using at most 200,000 sampled pixels. White matter is the higher-retardance group.
4. **Cleanup:** white or gray islands smaller than `--min-area` are merged into the other class.

Report `settings` record the method and every parameter, defaults included. Contrast indices are checked against the number of images per row. Damage (4) is not predicted.

**Feature choice (exploration on 10 low-res sections per subject, no labels yet).** On retardance alone all three variants give stable white-matter fractions (Otsu and k-means 15-47% of tissue; GMM up to about 15 points higher because it allows unequal class spreads). Adding cross-polarization, or reflectivity, makes clustering split along variation unrelated to gray/white on Moe (91-98% "white"), so the default clusters on retardance only. `--features 0,1` reproduces the comparison; it is a channel ablation to repeat once reference labels exist.

**Known limitations.** Enclosed gel gaps (for example between cerebellar folia) are labeled fluid when larger than `--min-fluid-area`. The area defaults were chosen by eye on low-res sections and should be tuned against reference labels. GMM is unstable on nearly empty end sections. A section that is almost all tissue, with little gel, would have its tissue split by the repeated Otsu.

## MRI pseudo-labels

`brainseg.mri_labels` makes reference labels from each brain's ex vivo MRI, following the lab's suggestion to segment the MRI with an MRI tool and carry the result to the PS-OCT. Exploration and figures: `notebooks/02_mri_pseudo_labels.ipynb`. Requires the `mri` extra (`antspyx`, `fslpy`).

1. **Segment:** three-class Atropos on FA, T2 and log-MD inside the MRI brain mask (0.4 mm).
2. **Name:** the highest-MD class is fluid only if its median MD is at least 1.5x the brain's (Vlad yes, Moe no); the lowest-FA remaining class is gray matter, the rest white matter.
3. **Partial volume:** high-FA "fluid" deep in the brain (corpus callosum, white matter next to ventricles) becomes white matter; high-FA "fluid" within 3 voxels of the surface, and voxels whose largest posterior is below 0.6, become 255.
4. **Warp:** `warp()` resamples the labels into PS-OCT slide-deck space through the lab's `MRI_to_PSOCT_warpfield` (FNIRT, nearest neighbour, via fslpy; ~25 GB RAM).
5. **Optional boundary band:** `ignore_boundaries()` sets pixels within a radius of a different label to 255, so scores are not dominated by the MRI's voxel-scale blockiness. Half an MRI voxel (4 pixels on the slide decks) gives a band one voxel wide. Report scores with and without it.

Checks so far (no hand labels): PS-OCT retardance separates MRI white from gray matter with AUC 0.87 (Vlad) and 0.89 (Moe) in MRI space, and 0.86 / 0.88 after warping. Fluid is small (Vlad, 1.5% of brain) or absent (Moe), and sulcal fluid is below MRI resolution. These are references from another modality at 0.4 mm: scores against them measure agreement with the MRI, not accuracy. Overlays fit Moe closely and Vlad more loosely, especially near the midline.

## U-Net on consensus labels

`brainseg.methods.unet` is a 2D U-Net (4 levels, 16 base channels) that sees only PS-OCT. Exploration and figures: `notebooks/04_unet_consensus_labels.ipynb`. Requires the `unet` extra (PyTorch).

1. **Labels:** for every slide-deck section, `consensus()` keeps pixels where the warped MRI labels and the classical `otsu` segmentation agree and sets the rest to 255, so no pixel is learned from that only one modality supports. Unimaged pixels and damage are never learned from.
2. **Input:** retardance and reflectivity, each scaled to its imaged 1st/99th percentiles per section.
3. **Training:** 256 x 256 patches centred uniformly on eligible labelled pixels across all training sections, random flips and 90 degree rotations, cross-entropy ignoring 255, AdamW with a one-cycle schedule (4000 steps of 16 patches). Trained on one brain and tested on the other, in both directions.
4. **Prediction:** whole sections at once; unimaged pixels are background.

Patch sampling uses per-row cumulative label counts, so sparse labels between grid points remain eligible without storing a coordinate for every pixel. The seed controls both patch selection and augmentation. This replaces the original every-eighth-pixel sampling grid; rerunning training with the same seed will therefore produce different models from the original experiments. Notebook 04 uses `outputs/unet/{train}_model_uniform.pt` so an existing grid-trained `_model.pt` is never reused. The results below come from rerunning notebook 04 with this sampler.

**Results — uniform sampling** (one run per direction, seed 0, trained on MPS, which is not bit-for-bit reproducible; agreement with the MRI labels on notebook 03's 20 sections per brain): trained on Moe and tested on Vlad, gray/white Dice is 0.81 / 0.76, the same as the classical methods within their intervals. Trained on Vlad and tested on Moe, it is worse (background 0.79, gray 0.79, white 0.75; otsu 0.90 / 0.82 / 0.78) because it labels Moe's bright, tile-patterned gel as tissue, which Vlad's dark gel never showed it. Keeping otsu's tissue mask and taking only the U-Net's gray/white choice inside it (`unet_masked` in the notebook) removes that failure: Moe scores 0.90 / 0.82 / 0.76, the same as otsu. The U-Net alone predicts no fluid, since the consensus labels contain almost none. Inside tissue it agrees with otsu on 95% of pixels in both brains: trained on these labels, it reproduces the classical gray/white split and cannot show a gain over it on this benchmark. The original every-eighth-pixel sampler gave the same picture: only Moe's background Dice moved by more than 0.01 (0.76 before, 0.79 now; 0.77 and 0.81 with the boundary band).

## Training sets for a PS-OCT-only model

The aim is a model that labels new sections from PS-OCT alone. `brainseg build-dataset` turns one brain's registered slide deck into its training set: for every section with MRI tissue, the retardance and reflectivity images, a label PNG, a source map and a `manifest.csv` row that every other command reads.

```bash
brainseg build-dataset --retardance data/moe/warp/Ret_slide_deck.nii.gz --reflectivity data/moe/warp/Ref_slide_deck.nii.gz \
  --mri-labels outputs/moe_labels_psoct.nii.gz --sample-id moe --axis 1 \
  --mapping data/moe/slidedeck_slice_mapping.json --output data/training_sets/moe_assisted
```

For Vlad use `--axis 0 --floor 32.5`. Labels in the default `assisted` mode:

- **Optical:** otsu gray and white matter (otsu's "fluid" is mostly enclosed gel, so it is not trusted).
- **MRI fill:** only where the optical image cannot decide: dark gaps inside the optical tissue outline (otsu's "fluid" is mostly enclosed gel, so it is not trusted as such) and pixels at the dropout `--floor`. A fill needs an MRI label that is unchanged one MRI voxel away along every axis (7 pixels in-plane and 2 sections through-plane at 0.4 / 0.055 / 0.2 mm), the slide-deck counterpart of the six-shift audit in the MRI-assisted sections. MRI fluid in an enclosed optical gap is kept even when it fails that check: ventricles are thin next to a 0.4 mm voxel (only 2% of Vlad's MRI fluid is shift-stable), and the two modalities agreeing stands in for it. Gel around the brain is never filled: there the MRI outline reaches past the tissue where registration is off, and on Vlad 89% of the MRI fluid next to the tissue sat on that gel. Moe's MRI labels contain no fluid, so its training set has none.
- **Background:** where otsu and the MRI both say background and the signal is not at the floor.
- **Not learned from (255):** everything else, including uncertain MRI, unstable MRI fills, dropout outside the brain and unimaged pixels.

`--mode consensus` keeps only pixels where MRI and otsu agree, as notebook 04 does. `sources/` records 0 background, 1 optical, 2 MRI and 255 ignored per pixel, and `report.json` gives the counts per section. The manifest carries `pixel_size_mm`, so `brainseg segment` and `predict` report HD95 in um on these sections.

These labels are a teacher, not a reference: optical labels are otsu and fills are MRI, so a model trained on them learns to reproduce both. Score models on a held-out brain against the shift-stable MRI labels, and have the lab review a few predictions.

## Benchmark outputs

- Per-class Dice, IoU, precision, recall, support, and a 5 x 5 confusion matrix in ID order 0-4.
- Per-class HD95 (95th-percentile symmetric surface distance) for each section, in pixels and, for rows with a `pixel_size_mm` manifest column, in um; per-brain HD95 is the mean of its sections. Tissue volume fractions (classes 1-3) for reference and prediction.

## Comparing runs

`brainseg compare` collects any number of runs into one long-format CSV: one row per run, brain (`sample_id`), class and metric, with the mean over that brain's annotated sections and a 95% percentile-bootstrap interval (2000 resamples, seeded). Metrics are `dice`, `iou`, `hd95_px`, `hd95_um` and `vf_error` (absolute difference between predicted and reference tissue fraction), plus the tissue-macro Dice as class `macro_tissue`. Undefined values (for example HD95 for a class absent from a section) are left out, and `n` says how many sections each row uses; a single section gets no interval. Brains are never pooled.

```bash
brainseg compare outputs/gmm_test outputs/otsu_test outputs/rf_test --output results/table.csv
```

The run name is the directory holding `report.json`, so give each run (method and settings) its own output directory.
- Tissue macro metrics and volume fractions cover gray matter, white matter and fluid; they exclude background and damage but include mistakes to/from them.
- Pixels marked 255 in the reference are ignored. So are unimaged pixels: NaN in any contrast, or zero in every contrast (how the registered slide decks mark them). Undefined ratios are JSON `null`; macros average defined classes. Always inspect class support before comparing scores.
- Per-brain metrics pool that brain's annotated sections; mean sample macro Dice weights each annotated brain equally. Pooled scores also appear and can favor larger samples.
- Model metadata stores train sample IDs, train image/mask hashes, manifest hash, seed, sampling budget, and dependency versions. Reports store image/model/manifest hashes. Preserve both the model and the original manifest with each run.

## Next research phases

No expert hand labels will be made, so references come from the segmentations themselves, with the MRI labels as the only independent check.

1. Inspect failures at tissue boundaries and artifacts, and tune settings on one brain while scoring on the other.
2. Add cross-polarization as a U-Net input and compare against the same held-out-brain split.
3. Extend to aligned 3D PS-OCT with physical spacing and boundary metrics.
4. Add chunked Zarr processing and LSFM with explicit distortion/registration checks; compare samples and modalities separately.
