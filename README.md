# ResNet101 · 3D-printed object defect classification

IDAT7215 · Reproduction of Ahsan et al. (ESWA 2024): a frozen ImageNet **ResNet101**
plus a small trained head for binary defect detection, run on the paper's three
studies. The paper reports 0.91 (Adam) for ResNet101 in Study One — this reproduction shows the number
comes from training configuration, not task difficulty: **all three studies reach
1.000 test accuracy** after tuning the learning rate from 1e-3 to 1e-4, with
validation loss decreasing monotonically and no early stopping triggered.

## Results

All runs: Adam, lr = 1e-4, 15 epochs, batch 30, seed 42. Studies One/Two use a
stratified random 70/15/15 split; Study Three re-splits the Study One photos by
capture time (train on early frames, test on later ones).

| Metric | Study One (42 test) | Study Two (454 test) | Study Three (42 test) | Paper ResNet101 (Study One) |
|---|---|---|---|---|
| Accuracy | **1.000** | **1.000** | **1.000** | 0.91 |
| F1-score | **1.000** | **1.000** | **1.000** | 0.91 |
| AUC | **1.000** | **1.000** | **1.000** | - |

Training curves (accuracy / loss per epoch) for the three studies:

![Study One training curves](results_study_one/training_history.png)
![Study Two training curves](results_study_two/training_history.png)
![Study Three training curves](results_study_three/training_history.png)

**Why the perfect scores are the finding, not a bug.** The dataset is time-lapse
frames of the *same* printed cylinders: consecutive frames are near-duplicates and
a defect persists once it appears. No split of this data — random or even
time-ordered — can measure generalization to independent print runs, so these
numbers are "performance on this printing session", not deployment-level accuracy.
Per-image predictions, split manifests and figures are kept in each
`results_study_*/` folder for audit.

## Quick start

```bash
pip install tensorflow numpy pandas scikit-learn matplotlib pillow
```

1. Download [AMdataset](https://github.com/mahsan2/AMdataset) and keep its layout
   (`dataset/` with `badcylinder` + `goodcylinder`, `Augmented_data/` with
   `Badaug` + `Goodaug`).
2. Open `resnet101_3defect_detection.ipynb`, set `DATA_ROOT` (Step 2) to your local
   `AMdataset-main` folder.
3. Restart Kernel & Run All Cells (~15 min on CPU for Study One).
4. Switch study by setting `STUDY = "one" | "two" | "three"` in Step 2 and re-run;
   each study writes to its own `results_study_*/` directory.

## Next

- **Evidence**: `results_study_*/` contains `metrics.csv` (full metric summary),
  `per_image_predictions.csv` (auditable per-image output), `split_*.csv`
  (exact split membership), `training_history.png` (training curves),
  `confusion_matrix.png` and `roc_curve.png`.
- **Method details**: see the notebook — Step 6 model definition, Step 7 training
  with EarlyStopping + LR-on-plateau + best-model checkpoint, Step 9 full test
  metrics (Accuracy / Precision / Recall / F1 / MCC / Kappa / AUC).
- **References**: [paper](https://doi.org/10.1016/j.eswa.2024.124293) ·
  [dataset](https://github.com/mahsan2/AMdataset) ·
  [authors' code](https://github.com/mahsan2/AM3d)
