# Sentinel-1 Flood Segmentation

Deep-learning flood mapping from **Sentinel-1 C-band SAR** before/after image pairs. Two models are used:

- an **Attention U-Net**, which fuses the two dates at the input;
- a **fully convolutional Siamese difference network (FC-Siam-diff)**, which models temporal change explicitly at every scale.

The project covers the full pipeline:

| Stage | What it does |
|---|---|
| Task I | Selecting and downloading Sentinel-1 scenes for two flood-affected districts of Assam, India |
| Task II | SAR preprocessing and unsupervised change-detection labels |
| Task III | Supervised segmentation networks trained, validated and used to rebuild district-wide flood maps |

The work was done as the course project for *CS F425 Deep Learning* (BITS Pilani, 2026) by Team 3: Bibek Nagpal (Golaghat) and Amey Gupta (Darrang).

<p align="center">
  <img src="figures/golaghat_flood_map.png" width="85%" alt="Golaghat flood map: FC-Siam-diff prediction compared with the Task II flood mask">
</p>

## Results at a glance

All metrics are computed on the flood class over valid pixels (threshold 0.5). The best epoch was always selected on a **development split** carved out of the training data. The validation split was never used for model or checkpoint selection.

| Model | Data | Validation IoU | Validation Dice | Precision | Recall |
|---|---|---|---|---|---|
| Attention U-Net (Model 1) | Dataset I (common course dataset) | **0.8746** | **0.9331** | 0.929 | 0.937 |
| FC-Siam-diff (Model 2) | Dataset II: Golaghat | **0.8563** | **0.9226** | 0.906 | 0.940 |
| FC-Siam-diff (Model 2) | Dataset II: Darrang | **0.7817** | **0.8775** | 0.899 | 0.857 |

Every model clearly beats a tuned, non-learned change threshold on |ΔVH|. That threshold reaches validation IoU 0.575 (Dataset I), 0.645 (Golaghat) and 0.627 (Darrang).

---

## Contents

1. [Study area and data](#1-study-area-and-data)
2. [Task I: scene selection and download](#2-task-i-scene-selection-and-download)
3. [Task II: SAR preprocessing and change-detection labels](#3-task-ii-sar-preprocessing-and-change-detection-labels)
4. [Task III: segmentation models](#4-task-iii-segmentation-models)
5. [Results](#5-results)
6. [Limitations](#6-limitations)
7. [Reproducing the results](#7-reproducing-the-results)
8. [Repository structure](#8-repository-structure)
9. [Data availability](#9-data-availability)
10. [References](#10-references)

---

## 1. Study area and data

Two districts of Assam affected by the 2026 monsoon floods were analysed. Both use Sentinel-1 IW Level-1 GRD (COG) products with dual polarisation (VV + VH).

| District | Before | After | Relative orbit | Platforms (before / after) |
|---|---|---|---|---|
| Golaghat | 2026-05-09 | 2026-08-08 | 143, ascending | Sentinel-1A / Sentinel-1D |
| Darrang | 2026-05-14 | 2026-08-13 | 41, ascending | Sentinel-1A / Sentinel-1D |

Within each district the two scenes share the relative orbit and pass direction. The viewing geometry is therefore identical, and geometric effects largely cancel in the before/after difference. Each scene covers the full district polygon (100% coverage).

Two patch datasets were used in Task III:

- **Dataset I** is a common dataset supplied by the course for two districts, identified by the patch prefixes A and K. It has 3,646 training and 470 validation patches of 64 × 64 pixels, each with `before_VV/VH`, `after_VV/VH` and `mask`. It is **not** included here (see [Data availability](#9-data-availability)).
- **Dataset II** was built by the team from their own Task II products with the course's patch generator. Settings: 64 × 64 patches, 10-pixel overlap (stride 54), at least 80% valid pixels, at least 1% flood. It contains **2,043 Golaghat** and **199 Darrang** patches. It is also not redistributed here.

## 2. Task I: scene selection and download

The scripts in [`preprocessing/task1_data_acquisition/scripts`](preprocessing/task1_data_acquisition/scripts) query the Copernicus Data Space Ecosystem (CDSE). They select and download the scenes and verify them.

- **`build_catalogue.py`** queries the CDSE OData catalogue for orbit-matched before/after pairs covering each district polygon.
- **`download_s1.py`** downloads the selected products. It handles OAuth (password grant with token refresh) and resumable transfers, and verifies checksums. Credentials are read from the environment (`CDSE_USERNAME`, `CDSE_PASSWORD`) or a local `.env`; none are stored in this repository.
- **`verify_dataset.py`** and **`safe_inspect.py`** perform product-level verification from each product's `manifest.safe`: mission, product type, polarisation, acquisition time and footprint coverage of the district.
- **`sar_preprocess.py`**, **`sar_change_analysis.py`**, **`sar_change_figure.py`** and **`suitability_gate.py`** do a lightweight σ⁰ before/after diagnostic. It uses 30 m multilooking, thermal-noise removal and GCP geocoding, and was used to check that each candidate district shows a real flood signal before it was committed to.

The chosen scenes and their provenance are recorded in [`metadata/selection.json`](preprocessing/task1_data_acquisition/metadata/selection.json).

The scripts expect the original project layout: they resolve paths relative to the parent folder of `scripts/`, and the district boundary shapefiles and downloaded products are not included. They are provided to document the method rather than as a turnkey package.

<p align="center">
  <img src="figures/golaghat_sar_change.png" width="85%" alt="Task I diagnostic: Golaghat before/after sigma0 and change">
</p>

## 3. Task II: SAR preprocessing and change-detection labels

[`Flood_Data_Preprocessing_speckle_filter.ipynb`](preprocessing/task2_sar_processing/Flood_Data_Preprocessing_speckle_filter.ipynb) runs a SNAP (`esa_snappy`) pipeline on each district. It follows the course-provided preprocessing workflow, extended to both polarisations and to district clipping. Its outputs were stripped here to keep the repository small; the executed figures are in the Task II report.

1. Apply precise orbit files.
2. Radiometric calibration to γ⁰ (VH main chain; the same call is repeated for VV).
3. Refined Lee speckle filtering on linear γ⁰.
4. Range-Doppler terrain correction to a 10 m UTM grid (EPSG:32646).
5. Collocation of the before and after images, then conversion to dB.
6. Change magnitude |γ⁰_after − γ⁰_before| on the dB bands.
7. K-means clustering (3 clusters) on the change magnitude.
8. Flood-mask construction.
9. Morphological cleaning, then clipping to the official district boundary.

Additional experiments are in separate notebooks:

- [`T1.ipynb`](preprocessing/task2_sar_processing/T1.ipynb): the same change detection on linear-scale γ⁰.
- [`T2.ipynb`](preprocessing/task2_sar_processing/T2.ipynb): the union (OR) of the VV and VH flood masks.
- [`T3.ipynb`](preprocessing/task2_sar_processing/T3.ipynb): the disagreement |VH − VV| between the two masks.

The **cleaned VH flood mask** is the ground truth for Task III. It contains 14,949 ha of flood in Golaghat and 698 ha in Darrang.

## 4. Task III: segmentation models

Both models take the four-band stack `[before_VV, before_VH, after_VV, after_VH]` (γ⁰ in dB) of a 64 × 64 patch at 10 m. They output a per-pixel flood probability.

### Common procedures

**No-data handling.**
- A pixel is invalid if any band is non-finite or exactly 0.
- A validity mask is carried through the pipeline. Invalid pixels are excluded from the loss and from every metric.
- Patches with less than 80% valid pixels are skipped.

**Minimum flood fraction.** Patches with less than 1% flood are removed. This keeps non-flood context (fields, rivers, permanent water) while avoiding empty patches.

**Spatial splits.** Neighbouring patches overlap by 10 pixels, so random splits would leak pixels across sets. Splits are therefore made by spatial blocks (8 × 8 grid positions for Dataset II). Training patches that overlap development or validation patches are removed.

**Model selection.** Early stopping and the best epoch are chosen on development IoU only.

**Input scaling.** Each band or polarisation is clipped to its 0.5–99.5 percentile range and standardised using statistics from valid training pixels.

**Augmentation.** The eight flips and 90° rotations, applied identically to all bands and masks.

**Loss and optimiser.**
- Loss: binary cross-entropy plus soft Dice, over valid pixels only.
- Optimiser: AdamW (learning rate 10⁻³, weight decay 10⁻⁴) with linear warm-up and cosine decay.
- Mixed precision on the GPU.
- Regularisation: He initialisation, batch normalisation and spatial dropout (p = 0.3) in the bottleneck.

**Reconstruction.** Every predicted patch is placed back at its geotransform on the full district grid, and overlapping probabilities are averaged before thresholding. Skipped locations are background. The result is written as a georeferenced GeoTIFF (flood = 255).

### Model 1: Attention U-Net (Dataset I)

The Attention U-Net [1, 2] fuses the two dates at the input as one four-channel image (early fusion). It has 7.85 M parameters.

- **Encoder:** four levels of two 3×3 convolution–BatchNorm–ReLU layers with 2×2 max pooling, at 32, 64, 128 and 256 channels.
- **Bottleneck:** 512 channels with spatial dropout.
- **Decoder:** transposed-convolution upsampling.
- **Attention gates:** additive gates on every skip connection let the decoder suppress irrelevant background such as unchanged fields, permanent water and speckle.

Training:
- Batch size 32, up to 80 epochs, early stopping with patience 15.
- Best development epoch: 53.
- 3,287 fitting, 357 development and 470 validation patches.

In a 30-epoch ablation the attention gates gave only a small gain over a plain U-Net of the same width (development IoU 0.8558 vs. 0.8532).

### Model 2: FC-Siam-diff (Dataset II, one model per district)

FC-Siam-diff [3] is a change-detection U-Net with 7.76 M parameters.

- **Shared encoder:** one Siamese encoder with shared weights describes the before image (VV, VH) and the after image (VV, VH).
- **Difference fusion:** the skip connections and the 512-channel bottleneck receive the absolute feature difference |f_after − f_before|, so change is modelled at every scale.
- **Date-order symmetry:** because only absolute differences reach the decoder, the prediction is identical if the dates are swapped. This matches how the Task II labels were defined.
- **Joint normalisation of both dates:** both dates are passed through the encoder as one batch. Batch-normalisation statistics are therefore computed over both dates jointly and stay consistent with inference. Normalisation statistics for the input are also pooled over both dates.

Each district has its own notebook and weights, trained only on that district's data.

| | Golaghat | Darrang |
|---|---|---|
| Patches (train / dev / val) | 1,207 / 230 / 426 | 127 / 19 / 39 |
| Batch size | 32 | 16 |
| Maximum epochs | 120 | 300 (15-epoch warm-up) |
| Early-stopping patience | 20 | 60 |
| Best development epoch | 60 | 111 |

For Golaghat, an early-fusion U-Net and an FC-Siam-conc variant were also evaluated on the development split:

| Model | Parameters | Training | Dev IoU | Dev Dice |
|---|---|---|---|---|
| Early-fusion U-Net | 7.76 M | 40 epochs | 0.8947 | – |
| FC-Siam-diff | 7.76 M | 40 epochs | 0.8730 | – |
| FC-Siam-diff (final) | 7.76 M | full, best epoch 60 | 0.8792 | 0.9357 |
| FC-Siam-conc | 9.73 M | full, best epoch 85 | 0.8786 | 0.9354 |

The plain early-fusion U-Net reached a slightly higher development IoU, by about 0.015. It was not adopted as Model 2 because it is essentially the Model 1 architecture without attention gates. FC-Siam-conc performed the same as FC-Siam-diff. FC-Siam-diff was kept because it is smaller and, like the labels, symmetric in the date order.

## 5. Results

### Model 1: Attention U-Net, Dataset I

| Split | IoU | Dice | Notes |
|---|---|---|---|
| Training (fit subset, 3,287) | 0.8879 | 0.9406 | precision 0.934, recall 0.948 |
| Development (357) | 0.8671 | 0.9288 | early stopping only |
| **Validation (470)** | **0.8746** | **0.9331** | precision 0.929, recall 0.937, pixel accuracy 0.954 |
| Baseline \|ΔVH\| > 3.75 dB, validation | 0.5750 | 0.7301 | non-learned threshold tuned on training data |

District A scores lower (validation IoU 0.725) than district K (0.892). District A contributes only 802 of the 4,116 patches.

In the reconstructed district mosaics, District A has IoU 0.724. District K has IoU 0.909 and a flooded area of 43,652 ha.

<p align="center">
  <img src="figures/model1_training_curves.png" width="95%" alt="Model 1 loss, IoU and Dice curves">
  <img src="figures/model1_validation_collage.png" width="80%" alt="Model 1 validation collage">
</p>

### Model 2: FC-Siam-diff, Golaghat

| Split | IoU | Dice | Notes |
|---|---|---|---|
| Training (1,207) | 0.8600 | 0.9247 | precision 0.906, recall 0.944 |
| Development (230) | 0.8792 | 0.9357 | early stopping and architecture choice |
| **Validation (426)** | **0.8563** | **0.9226** | precision 0.906, recall 0.940, pixel accuracy 0.958 |
| All 2,043 patches (test cell) | 0.8619 | 0.9258 | reproduced from the saved weights |
| Reconstructed map, covered locations | 0.8701 | 0.9306 | all 2,043 patches mosaicked |
| Baseline \|ΔVH\| > 7.5 dB, validation | 0.6452 | 0.7844 | non-learned threshold |

The reconstructed Golaghat map contains **15,484 ha** of flood; the Task II mask contains 14,949 ha. "Covered locations" are the locations covered by patches, where Dataset II has ground truth.

<p align="center">
  <img src="figures/golaghat_training_curves.png" width="95%" alt="Golaghat loss, IoU and Dice curves">
  <img src="figures/golaghat_validation_collage.png" width="80%" alt="Golaghat validation collage">
</p>

### Model 2: FC-Siam-diff, Darrang

| Split | IoU | Dice | Notes |
|---|---|---|---|
| Training (127) | 0.8401 | 0.9131 | precision 0.920, recall 0.906 |
| Development (19) | 0.7841 | 0.8790 | early stopping |
| **Validation (39)** | **0.7817** | **0.8775** | precision 0.899, recall 0.857, pixel accuracy 0.971 |
| All 199 patches (test cell) | 0.8182 | 0.9000 | reproduced from the saved weights |
| Reconstructed map, covered locations | 0.8230 | 0.9029 | all 199 patches mosaicked |
| Baseline \|ΔVH\| > 9.00 dB, validation | 0.6269 | 0.7707 | non-learned threshold |

Darrang has very little flood: 698 ha, 0.44% of the valid district area. The flood is split into 74 separate bodies with a median size of 7 ha, so a one-pixel boundary error is a large fraction of each object. The reconstructed map contains **676 ha** of flood.

<p align="center">
  <img src="figures/darrang_training_curves.png" width="95%" alt="Darrang loss, IoU and Dice curves">
  <img src="figures/darrang_flood_map.png" width="85%" alt="Darrang flood map compared with the Task II mask">
</p>

All saved notebook outputs, including training logs, curves, collages and maps, come from runs on a Tesla T4 GPU in Google Colab. The test cells were also re-run independently from the saved weights and reproduce the numbers above.

## 6. Limitations

- **Labels come from an unsupervised procedure.** The Task II ground truth was produced by change magnitude, K-means and morphological cleaning. The networks learn to reproduce that procedure, so the scores measure agreement with it, not with independently surveyed flood extents.
- **Small and imbalanced data.** Dataset II for Darrang has only 199 patches and 39 validation patches, so its estimates are sensitive to individual patches. In Dataset I, district A has far fewer patches than district K.
- **Change in Dataset I.** In Dataset I the flood-labelled pixels are darker in the `before_*` bands. This is the reverse of new open water, and the data were used exactly as supplied. For the same reason, date-swap augmentation was not used for Model 1.
- **Patch coverage.** Reconstructed maps are evaluated only where patches exist. Locations skipped by the patch filters (less than 80% valid or less than 1% flood) are returned as background.
- **Single scene pair per district, single season.** Generalisation to other sensors, seasons or regions was not tested.
- **Dataset I file names.** Dataset I is supplied without acquisition dates. Model 1's reconstructed GeoTIFFs therefore use the placeholder `YYYYMMDD` in their file names (`<District>_BeforeYYYYMMDD_AfterYYYYMMDD_mask.tif`).

## 7. Reproducing the results

### Environment

The notebooks were executed in Google Colab: Python 3, PyTorch with CUDA on a Tesla T4, and rasterio 1.5. To install the Task III dependencies locally:

```bash
pip install -r requirements.txt
```

The Task II notebooks additionally need ESA SNAP with `esa_snappy`. The Task I scripts need only `requests`, plus `numpy`/`rasterio` for the diagnostic scripts.

### Running inference with the trained weights (no retraining)

Each Task III notebook ends with a self-contained **test cell**. It holds all imports and the model definition, and installs `rasterio` if it is missing. It loads the saved weights, predicts one mask per patch, reports IoU/Dice when masks are present, and reconstructs the district flood map.

1. Open the notebook and copy its last cell into a script, or run it in Jupyter or Colab.
2. Set the three paths at the top of the cell:

   ```python
   TEST_DIR     = "/path/to/Dataset_II"                      # before_VH/ before_VV/ after_VH/ after_VV/ [mask/]
   WEIGHTS_PATH = "weights/Model_2_Golaghat_weights.pth"
   OUT_DIR      = "outputs/golaghat_test"
   ```
3. Run the cell. It works on a GPU or a CPU.

| Notebook | Weights | Test data |
|---|---|---|
| `notebooks/Model_1_UNet.ipynb` | `weights/Model_1_weights.pth` | a Dataset I split folder (for example `val/`) |
| `notebooks/Model_2_Golaghat.ipynb` | `weights/Model_2_Golaghat_weights.pth` | a Dataset II folder with `Golaghat_*` patches |
| `notebooks/Model_2_Darrang.ipynb` | `weights/Model_2_Darrang_weights.pth` | a Dataset II folder with `Darrang_*` patches |

**Dataset II layout.** Each patch is a set of single-band GeoTIFFs with the same ID in each band folder, for example `before_VV/Golaghat_012_034.tif`. The optional `patch_index.csv` lists `id,row,col`. A Model 2 test cell uses only the patches whose IDs start with its own district name.

Each weight file is a PyTorch checkpoint. Besides the `state_dict`, it stores the architecture settings, band order, normalisation parameters, threshold and no-data settings needed for inference.

### Retraining

Running a notebook top to bottom retrains its model. The training cells expect the patch dataset as a zip on Google Drive, for example `MyDrive/Dataset_II.zip`; change `DATA_ZIP`/`DATA_ROOT` in the data cell to use another location. Training was deterministic on the T4: a full re-run reproduced identical training logs and weights.

## 8. Repository structure

```
sentinel1-flood-segmentation/
├── README.md
├── requirements.txt
├── notebooks/                       Task III notebooks with all outputs kept (Colab, Tesla T4)
│   ├── Model_1_UNet.ipynb               Attention U-Net on Dataset I
│   ├── Model_2_Golaghat.ipynb           FC-Siam-diff on Dataset II, Golaghat
│   └── Model_2_Darrang.ipynb            FC-Siam-diff on Dataset II, Darrang
├── weights/                         Trained PyTorch checkpoints (~31 MB each)
│   ├── Model_1_weights.pth
│   ├── Model_2_Golaghat_weights.pth
│   └── Model_2_Darrang_weights.pth
├── preprocessing/
│   ├── task1_data_acquisition/
│   │   ├── scripts/                     CDSE catalogue query, download, verification, SAR diagnostics
│   │   └── metadata/selection.json      Selected Sentinel-1 products and provenance
│   └── task2_sar_processing/            SNAP preprocessing and change-detection notebooks
│       ├── Flood_Data_Preprocessing_speckle_filter.ipynb   (outputs stripped)
│       ├── T1.ipynb  T2.ipynb  T3.ipynb
├── reports/                         Project reports (PDF)
│   ├── Task_I_Data_Acquisition_Report.pdf
│   ├── Task_II_SAR_Preprocessing_Report.pdf
│   └── Task_III_Flood_Segmentation_Report.pdf
└── figures/                         Figures used in this README and the reports
```

## 9. Data availability

**No datasets are distributed in this repository.**

- **Sentinel-1 scenes** are available free of charge from the [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/). The exact products are listed in `selection.json`. Figures derived from them contain modified Copernicus Sentinel data (2026).
- **Dataset I** was provided by the course instructors for this assignment and is not redistributed.
- **Dataset II** and the Task II rasters were derived by the team from Sentinel-1 data using course-provided tools. They are not included because of their size and the course context. They can be regenerated with the Task II pipeline and the patch settings given above.
- **District boundary shapefiles** were supplied by the course and are not included.

## 10. References

1. O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional networks for biomedical image segmentation.* MICCAI 2015.
2. O. Oktay et al. *Attention U-Net: Learning where to look for the pancreas.* MIDL 2018. arXiv:1804.03999.
3. R. Caye Daudt, B. Le Saux, A. Boulch. *Fully convolutional Siamese networks for change detection.* IEEE ICIP 2018, pp. 4063–4067.
4. F. Milletari, N. Navab, S.-A. Ahmadi. *V-Net: Fully convolutional neural networks for volumetric medical image segmentation.* 3DV 2016.
5. I. Loshchilov, F. Hutter. *Decoupled weight decay regularization.* ICLR 2019.
6. J.-S. Lee. *Refined filtering of image noise using local statistics.* Computer Graphics and Image Processing 15(4), 1981.
7. R. Torres et al. *GMES Sentinel-1 mission.* Remote Sensing of Environment 120, 2012.
8. A. Paszke et al. *PyTorch: An imperative style, high-performance deep learning library.* NeurIPS 2019.

---

The full methodology, figures and discussion are in the [Task III report](reports/Task_III_Flood_Segmentation_Report.pdf). Data acquisition and preprocessing are documented in the [Task I](reports/Task_I_Data_Acquisition_Report.pdf) and [Task II](reports/Task_II_SAR_Preprocessing_Report.pdf) reports.
