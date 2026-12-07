"""Small shared helpers: seeding, device selection and the logistic function."""
import random

import numpy as np
import torch

from .config import SEED

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = DEVICE.type == 'cuda'
GPU_NAME = torch.cuda.get_device_name(0) if USE_AMP else 'CPU'


def set_seed(seed=SEED):
    """Seed every generator so that each run starts from the same state."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sigmoid(logits):
    return 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))
