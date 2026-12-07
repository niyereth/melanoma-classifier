# Workflow and Experiment Protocol

```mermaid
flowchart TD
    A["ISIC 2020 training JPEGs + labels<br/>33,126 images, 2,056 patients"] --> B["Resize once<br/>square 384 · pad 384 · square 512<br/>+ image hashes"]
    B --> C["Restore Milestone C patient split"]
    C --> D["Holdout: 20% of patients<br/>sealed"]
    C --> E["Development: 80% of patients<br/>5 patient-grouped folds"]
    E --> F["Remove duplicates<br/>(hashes + ISIC list)"]
    F --> G["Stage 1: ablations on fold 0<br/>pad 384 · 512 px · stronger regularization"]
    G --> H["Stage 2: 5-fold CV<br/>image-only and multimodal"]
    H --> I["Stage 3: Platt calibration and<br/>0.90-sensitivity cutoff on out-of-fold predictions"]
    I --> J["Freeze decisions<br/>frozen_decisions.json + SHA-256"]
    J --> K["Stage 4: holdout, evaluated once<br/>5-model ensemble + flip TTA"]
    D --> K
    K --> L["Error analysis<br/>subgroups · artifact proxies · Grad-CAM"]
```

## Pre-specified decision rules

1. **Ablations.** I adopt a change to the Milestone C setup only if its fold-0 ROC-AUC is at least 0.005 higher. I do not combine changes.
2. **Metadata.** The multimodal model replaces image-only only if its pooled out-of-fold ROC-AUC is at least 0.005 higher.
3. **Calibration and cutoff.** I fit Platt scaling and the cutoff for 0.90 sensitivity on out-of-fold predictions only, and I report isotonic regression for comparison.
4. **Holdout.** I open the holdout once. The notebook refuses to continue if the frozen decisions change after that.

## Why patient-level splits and duplicate removal

Patients contribute many lesions, and 433 image pairs in the dataset have identical hashes. A random image-level split would let near-identical images of the same patient appear in both training and evaluation data, which inflates performance. Splitting by patient, and keeping one image per duplicate group, prevents this.
