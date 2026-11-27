# Lung Cancer Detection in 3D CT Scans

A 3D convolutional neural network that looks at small 3D cubes cut out of lung CT scans and decides whether each cube contains a lung nodule or healthy tissue. It is trained and tested on the [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) dataset.

This was my graduation project for the B.Sc. in Information Technology at Qassim University, supervised by Dr. Shabana Habib.

## Why 3D

A CT scan is a stack of 2D slices. A nodule is a 3D object, so on a single slice it can look like a small dot that is easy to confuse with a blood vessel cut across. Seen through several slices at once, the difference is much clearer: a vessel continues as a tube, while a nodule is a rounded blob. A 3D CNN slides its filters through height, width and depth together, so it can learn that shape directly instead of guessing from one slice at a time.

## Results

On the validation set of 1,727 cubes (850 nodule cubes and 877 healthy cubes):

| Metric | Value |
| --- | --- |
| Accuracy | **94.15%** (1,626 of 1,727) |
| ROC AUC | **0.9907** |
| PR AUC | **0.9906** |

| Class | Precision | Recall | F1-score | Cubes |
| --- | --- | --- | --- | --- |
| 0, healthy | 0.9450 | 0.9396 | 0.9423 | 877 |
| 1, nodule | 0.9380 | 0.9435 | 0.9408 | 850 |

The model missed 48 nodule cubes (false negatives) and flagged 53 healthy cubes as nodules (false positives). The two classes are close in every metric, so the model isn't simply favoring one answer.

These are cube-level results: each number is about single 48³ cubes, not whole patients.

<p align="center">
  <img src="docs/images/confusion_matrix.png" width="32%" alt="Confusion matrix">
  <img src="docs/images/roc_curve.png" width="32%" alt="ROC curve">
  <img src="docs/images/pr_curve.png" width="32%" alt="Precision-recall curve">
</p>

## How it works

```text
LIDC-IDRI CT scans (DICOM slices + radiologist annotations)
  │
  ▼
1. Rebuild the 3D volume       pylidc scan.to_volume() → Hounsfield Units (HU)
2. Resample                    target spacing 1 × 1 × 1 mm (scipy zoom)
3. Lung window + normalize     level −600 HU, width 1500 HU → values in [0, 1]
4. Mask                        drop the padding outside the scanner's field of view
5. Cut 48 × 48 × 48 cubes      positive: centered on each annotated nodule
                               negative: random locations inside the mask
6. Stratified 80/20 split      same nodule/healthy ratio in train and validation
  │
  ▼
7. Train the 3D CNN            keep the checkpoint with the best validation AUC
  │
  ▼
8. Evaluate                    confusion matrix, precision, recall, F1, ROC AUC, PR AUC
```

### Preprocessing (`src/preprocess_3d.py`)

- **Rebuilding the volume.** pylidc reads every DICOM slice of a scan and stacks them into one 3D array of Hounsfield Units, the standard unit for tissue density in CT (air is about −1000, water is 0, bone is several hundred and up).
- **Resampling.** Scans are taken on different machines with different slice thicknesses (often 0.7 mm across a slice but 2.5 mm between slices). The resampling step (`resample_isotropic` in `utils_3d.py`) targets 1 mm per voxel, so that a 48-voxel cube covers a similar amount of tissue from one scan to the next.
- **Lung windowing.** Radiologists view lungs through a "window" of HU values. I use a level of −600 HU and a width of 1500 HU, then scale that range to 0 to 1. Values outside it, like metal implants, are clipped, because they add noise and say nothing about nodules.
- **Positive cubes.** For every radiologist annotation, the script finds the nodule's center (from pylidc's centroid, with the bounding box as a fallback) and cuts a 48³ cube around it. Cubes that fall partly outside the scan are zero-padded.
- **Negative cubes.** One negative per positive, from a random location in the same scan, so the model has to tell nodules apart from other tissue of the same patient. Scans without any annotations add 2 negatives each, which adds variety.
- **Split.** The cubes are shuffled and split 80/20, stratified so both sets have the same balance of classes. The random seed is fixed (1337), so rerunning gives the same cubes and the same split.

### Data used

LIDC-IDRI has 1,018 CT scans and 244,527 images (about 133 GB). On a desktop with a Ryzen 5 5600 and 16 GB of RAM, the full dataset ran out of memory. I used the first **606 scans (145,563 images)**, about 60% of the dataset, which produced **about 8,600 cubes**. Preprocessing takes roughly two hours on that machine.

### Model (`src/train_3dcnn.py`)

A small 3D CNN with about 300,000 parameters:

```text
Input 48×48×48×1
Conv3D 16 (3×3×3, ReLU) → MaxPool3D   → 24³
Conv3D 32 (3×3×3, ReLU) → MaxPool3D   → 12³
Conv3D 64 (3×3×3, ReLU) → MaxPool3D   → 6³
Conv3D 128 (3×3×3, ReLU)
GlobalAveragePooling3D
Dense 64 (ReLU) → Dropout 0.3
Dense 1 (sigmoid) → probability that the cube contains a nodule
```

- Adam optimizer (learning rate 0.001), binary cross-entropy loss, batch size 8, 50 epochs
- Mixed precision (float16) and GPU memory growth, to fit on a consumer GPU
- The checkpoint with the highest validation AUC is kept (`lidc_3dcnn.keras`), and the last epoch is saved too (`lidc_3dcnn_final.keras`)

### Getting it to run on 16 GB

The first versions took many hours per run and often crashed with out-of-memory errors. I lowered the batch size to 8, kept the filter counts at 16 → 128 (wider layers didn't fit), and used 48³ cubes instead of the 64³ or 96³ common in clinical work. That brought training down to a few hours and stopped the crashes.

### Evaluation (`src/eval_metrics.py`, `src/make_result_figures.py`)

The best checkpoint predicts a probability for every validation cube. A threshold of 0.5 turns these into labels for the confusion matrix, precision, recall and F1. ROC AUC and PR AUC are computed from the raw probabilities, so they show how well the model ranks nodules above healthy tissue at every possible threshold, not just at 0.5. In a medical setting this matters: you might lower the threshold to catch more nodules and accept more false alarms.

## Limitations and what I'd fix next

1. **"Positive" means "annotated nodule", not "confirmed cancer".** LIDC-IDRI annotations mark nodules of 3 mm and larger, and many of them are benign. The radiologists' malignancy ratings (1 to 5) are in the dataset, but this pipeline doesn't use them. So the model is a nodule detector. A cancer classifier would need those ratings as labels.
2. **Cube-level, not patient-level.** The model says whether one cube contains a nodule. A clinical tool would scan the whole lung and give one answer per patient.
3. **Hardware limits.** 606 of the 1,018 scans, 48³ cubes and a small network. A 3D ResNet, DenseNet or a vision transformer, bigger cubes and the full dataset would likely help, but they didn't fit in 16 GB.

## Setup

Tested on Windows 10 with Python 3.10. TensorFlow 2.10 is the last version with native GPU support on Windows, and it doesn't support Python 3.11 or newer.

### 1. Download LIDC-IDRI

1. Go to the [LIDC-IDRI page](https://www.cancerimagingarchive.net/collection/lidc-idri/) on The Cancer Imaging Archive and scroll to **Data Access**.
2. Install the **NBIA Data Retriever** from the link there.
3. Click the **Download** button (about 133 GB). This downloads a small `.tcia` manifest file.
4. Open the manifest. The Data Retriever opens and downloads the dataset to a folder you choose.

### 2. Install and configure pylidc

```bash
git clone https://github.com/bkalbaraq/lung-cancer-detection-3d-cnn
cd lung-cancer-detection-3d-cnn
pip install -r requirements.txt
```

pylidc needs to know where the dataset is. Create `pylidc.conf` in your user folder (`C:\Users\<you>\pylidc.conf` on Windows, `~/.pylidcrc` on Linux or macOS):

```ini
[dicom]
path = H:\LIDC-IDRI
warn = True
```

Change the path to wherever you downloaded LIDC-IDRI.

### 3. Run the pipeline

Run everything from the repository root:

```bash
python src/preprocess_3d.py --limit 606   # the 606 scans used above, about 2 hours
                                          # (--limit 20 for a quick test, no flag for all scans)
python -m src.train_3dcnn            # prints "Best val AUC" at the end
python -m src.eval_metrics           # confusion matrix, classification report, ROC AUC, PR AUC
python -m src.make_result_figures    # saves the three figures
```

Preprocessing writes `X_train.npy`, `y_train.npy`, `X_val.npy` and `y_val.npy` to `data/lidc_3d/`. Training saves the models to the folder you run it from, and the figures go to `data/lidc_3d/`.

Settings like cube size, batch size, learning rate and the number of negatives per positive are in `src/config.py`. If you run out of memory, lower `BATCH` first, then try a 32³ cube.

## Project structure

```text
src/
  config.py               paths and all settings
  utils_3d.py             resampling, cube cropping, lung windowing
  preprocess_3d.py        scans → labeled 3D cubes → train/validation arrays
  train_3dcnn.py          builds and trains the 3D CNN
  eval_metrics.py         metrics on the validation cubes
  make_result_figures.py  confusion matrix, ROC and PR curve images
docs/images/              figures used in this README
```

## Dataset credit

Armato III, S. G., et al. (2011). The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A completed reference database of lung nodules on CT scans. *Medical Physics*, 38(2), 915–931. Data from [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/lidc-idri/).
