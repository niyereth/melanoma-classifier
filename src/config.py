"""Project-wide paths, constants and experiment configurations.

Mirrors Section 1 of notebooks/milestone_e_final_experiments.ipynb. Paths default to the
Colab layout and can be overridden with environment variables when running elsewhere.
"""
import os
from pathlib import Path

SEED = 42

# Locations. DATA_DIR holds the resized image cache; OUTPUT_ROOT holds runs and results.
DATA_DIR = Path(os.environ.get('MELANOMA_DATA_DIR', '/content/data'))
RAW_DIR = Path(os.environ.get('MELANOMA_RAW_DIR', '/content/raw'))
OUTPUT_ROOT = Path(os.environ.get('MELANOMA_OUTPUT_DIR', 'outputs'))
RUNS_DIR = OUTPUT_ROOT / 'runs'              # one folder per (configuration, fold)
RESULTS_DIR = OUTPUT_ROOT / 'results'
LOCAL_CHECKPOINT_DIR = OUTPUT_ROOT / 'checkpoints'

# Official data source (ISIC archive) and expected sizes, used as integrity checks.
ISIC_URL = 'https://isic-archive.s3.amazonaws.com/challenges/2020/'
ISIC_IMAGES = ('ISIC_2020_Training_JPEG.zip', 24_707_698_022)
EXPECTED_IMAGES = 33126
EXPECTED_SPLIT = {'train': 20587, 'validation': 5879, 'holdout': 6660}
VARIANTS = {'square_384': 384, 'pad_384': 384, 'square_512': 512}

# Training hyperparameters (unchanged from Milestone C).
BATCH_SIZE = 16
EVAL_BATCH_SIZE = 64
NUM_WORKERS = min(12, os.cpu_count() or 2)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
HEAD_LR = 1e-4
BACKBONE_LR = 1e-5
MIN_LR = 1e-6
POS_WEIGHT_CAP = 20.0
PATIENCE = 5
MAX_HOURS_PER_RUN = 2.0
N_FOLDS = 5

# Evaluation settings.
N_BOOTSTRAP = 1000
TARGET_SENSITIVITY = 0.90
TARGET_SPECIFICITY = 0.70
MIN_GAIN = 0.005   # smallest ROC-AUC gain that justifies a more complex choice

# Milestone C configuration, then one change per ablation.
BASE_CONFIG = {'name': 'base_384', 'variant': 'square_384', 'size': 384, 'metadata': False,
               'augmentation': 'standard', 'max_epochs': 15, 'warmup_epochs': 2,
               'weight_decay': 1e-4, 'dropout': 0.50}
ABLATION_CHANGES = {
    'pad_384': {'variant': 'pad_384'},
    'square_512': {'variant': 'square_512', 'size': 512},
    'regularized_384': {'augmentation': 'strong', 'max_epochs': 10, 'weight_decay': 1e-3},
}
ABLATION_CONFIGS = {'base_384': BASE_CONFIG,
                    **{name: {**BASE_CONFIG, **changes, 'name': name}
                       for name, changes in ABLATION_CHANGES.items()}}
