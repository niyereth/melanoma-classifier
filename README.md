# Deep Learning for Melanoma Classification (SIIM-ISIC 2020)

Final project for AIT-716 Advanced Artificial Intelligence, Capitol Technology University.
Author: Niyereth Patarroyo Ramos.

I trained an ImageNet-pretrained **EfficientNet-B3** to rank dermoscopic images by melanoma risk. The project covers patient-level evaluation, duplicate removal, single-change ablations, five-fold cross-validation, probability calibration, and one evaluation of a sealed holdout of 412 patients.

> **Research prototype, not a diagnostic device.** Scores prioritize lesions for clinical review; they do not diagnose melanoma. The training data has no skin-tone labels, so performance across skin tones is unknown.

## Results

I evaluated the final model once, on a sealed holdout of 412 patients (6,587 images, 122 melanomas) that I set aside in Milestone B and did not open until every decision was frozen.

| | Milestone C prototype (validation fold) | Milestone E final model (sealed holdout) |
|---|---|---|
| Model | single image-only EfficientNet-B3, 384 px | 5-fold image-only EfficientNet-B3 ensemble, 512 px, flip TTA |
| ROC-AUC (95% CI) | 0.880 (0.836–0.920) | **0.930 (0.909–0.947)** |
| PR-AUC (95% CI) | 0.167 (0.112–0.271) | **0.269 (0.186–0.367)** |
| Sensitivity at specificity 0.70 | 0.919 | **0.967 (0.931–0.992)** |
| Brier score | 0.067 (uncalibrated) | **0.016 (Platt-calibrated)** |
| At the frozen cutoff | – | sensitivity 0.943, specificity 0.751, precision 0.067 (115 of 122 melanomas found) |

Other findings:

- **Ablations (fold 0):** 512-px input beat the Milestone C setup by 0.0057 ROC-AUC and cleared the pre-specified 0.005 margin. Aspect-preserving padding and stronger regularization did not.
- **Metadata:** the multimodal model did not beat image-only in five-fold cross-validation (difference −0.002, 95% CI −0.008 to +0.004), so I kept the image-only model.
- **Calibration:** Platt scaling cut the holdout expected calibration error from 0.123 to 0.004.
- **Error analysis:** specificity was lowest on the head and neck (0.49), and false alarms rose with the hair proxy.

Full tables and figures are in [`results/milestone_e/`](results/milestone_e/).

The final report is in [`report/MilestoneE_NiyerethPatarroyoRamos.pdf`](report/MilestoneE_NiyerethPatarroyoRamos.pdf).

## Repository structure

```
melanoma-classifier/
├── README.md                  # this file
├── requirements.txt           # Python dependencies
├── notebooks/
│   ├── milestone_c_prototype.ipynb          # first working pipeline (Kaggle, T4)
│   └── milestone_e_final_experiments.ipynb  # final experiments with outputs (Colab, A100), source of reported results
├── src/                       # the same code as the Milestone E notebook, organized by purpose
│   ├── config.py              # paths, hyperparameters, experiment configurations
│   ├── utils.py               # seeding, device, logistic function
│   ├── data_prep.py           # download ISIC 2020, build the three image caches and hashes
│   ├── splits.py              # Milestone C patient split, 5 folds, duplicate removal
│   ├── datasets.py            # metadata preprocessing, transforms, Dataset, DataLoader
│   ├── model.py               # EfficientNet-B3 + metadata branch + multi-sample dropout
│   ├── train.py               # training loop, TTA prediction, resumable fold runs (CLI)
│   ├── metrics.py             # bootstrap CIs, calibration error, Platt scaling, Wilson CIs
│   ├── evaluate.py            # fold-ensemble holdout prediction, artifact proxies
│   └── gradcam.py             # Grad-CAM and heatmap location summary
├── results/
│   ├── milestone_c/           # metrics, histories and figures from the prototype run
│   └── milestone_e/           # final metrics, holdout results and figures
├── docs/
│   └── workflow.md            # pipeline diagram and experiment protocol
└── report/
    └── MilestoneE_NiyerethPatarroyoRamos.pdf  # final project report
```

## Environment setup

**Google Colab (recommended; I produced the reported results this way).** Colab already includes every dependency. I ran the full experiment on one A100 (about 8.5 hours of wall time, 8.1 hours of training); a T4 is enough for the quick check.

**Local or other Linux machine with an NVIDIA GPU:**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

You need Python 3.10 or newer and PyTorch 2.3 or newer. The data pipeline uses `fork` multiprocessing, so it runs on Linux, including Colab.

## How to run

### Option 1: notebook (reproduces the reported results)

1. Create `MyDrive/melanoma_E/inputs/` in Google Drive and upload the Milestone C `results.zip`, which contains `split_manifest.csv`. That file fixes the patient split, so the holdout keeps the same patients.
2. Open `notebooks/milestone_e_final_experiments.ipynb` in Colab.
3. Quick check: set `FAST_DEV_RUN = True`, then Runtime → Run all. This uses a tiny subset and a stand-in holdout taken from development data.
4. Full run: set `FAST_DEV_RUN = False`, then Run all. If the runtime disconnects, Run all again. The notebook reloads finished runs from Drive.

The first run downloads the official training JPEGs (24.7 GB) from the ISIC archive and caches the resized images on Drive. `PREP_ONLY = True` performs only this step and can run on a CPU runtime.

### Option 2: modules

```bash
export MELANOMA_DATA_DIR=/path/to/cache MELANOMA_RAW_DIR=/path/to/downloads MELANOMA_OUTPUT_DIR=outputs
python -m src.data_prep                                         # download + build image caches
python -m src.train --config base_384 --fold 0 --manifest split_manifest.csv
python -m src.train --config base_384 --fold 0 --metadata --manifest split_manifest.csv
```

`--config` takes `base_384`, `pad_384`, `square_512` or `regularized_384`. I executed the notebook to produce the reported results; the modules contain the same code, organized for reading and reuse.

## Method summary

- **Data:** SIIM-ISIC 2020 training set: 33,126 dermoscopic images from 2,056 patients, of which 584 are melanoma (1.76%). I resized every image once to square 384 px, aspect-preserving 384 px and square 512 px. I found duplicates from identical image hashes and the official ISIC duplicate list and kept one image per group (433 images removed).
- **Splits:** 20% of patients form a sealed holdout. The rest is split into five patient-grouped, stratified folds, so no patient appears in two splits.
- **Model:** EfficientNet-B3 pretrained on ImageNet. An optional metadata branch (age, sex, site → 512 → 128 units) joins the image features, and five dropout views (p = 0.5) share one classifier.
- **Training:** weighted binary cross-entropy (positive weight capped at 20), AdamW (head 1e-4, backbone 1e-5), 2 frozen warm-up epochs, cosine schedule, mixed precision, early stopping on validation ROC-AUC.
- **Protocol:** ablations on fold 0, then 5-fold cross-validation, then Platt calibration and a cutoff for 0.90 sensitivity fitted on out-of-fold predictions only. I then froze and hashed all decisions and evaluated the holdout once with a 5-model ensemble and flip test-time augmentation. See [`docs/workflow.md`](docs/workflow.md).
- **Evaluation:** ROC-AUC, PR-AUC, sensitivity at specificity 0.70, Brier score and expected calibration error, with 95% patient-level bootstrap intervals. Subgroups by sex, age and site with Wilson intervals, heuristic hair and vignette proxies, and Grad-CAM.

## Data and license

The images and labels are the **SIIM-ISIC 2020 Challenge Dataset** (International Skin Imaging Collaboration, 2020, https://doi.org/10.34970/2020-ds01), licensed **CC BY-NC 4.0**. This repository does not redistribute the dataset; the code downloads it from the official ISIC archive. Figures in `results/` show a small number of de-identified challenge images for illustration, with attribution to ISIC.

## References

- Ha, Q., Liu, B., & Liu, F. (2020). *Identifying melanoma images using EfficientNet ensemble: Winning solution to the SIIM-ISIC Melanoma Classification Challenge*. arXiv. https://arxiv.org/abs/2010.05351
- International Skin Imaging Collaboration. (2020). *SIIM-ISIC 2020 Challenge Dataset* [Data set]. https://doi.org/10.34970/2020-ds01
- Rotemberg, V., et al. (2021). A patient-centric dataset of images and metadata for identifying melanomas using clinical context. *Scientific Data, 8*, Article 34. https://doi.org/10.1038/s41597-021-00815-z
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*, 618–626. https://doi.org/10.1109/ICCV.2017.74
- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*, 6105–6114.
