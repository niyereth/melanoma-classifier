"""Holdout evaluation helpers: fold-ensemble prediction and artifact proxies.

The holdout is evaluated once, after all decisions are frozen (see the notebook, Section 5).
These functions are the building blocks used there.
"""
import cv2
import numpy as np
import torch

from .config import DATA_DIR, EVAL_BATCH_SIZE, RUNS_DIR
from .datasets import MelanomaDataset, fit_metadata, make_loader, make_transforms
from .model import build_model
from .train import predict, run_slug
from .utils import DEVICE


def ensemble_logits(config, folds, dev_df, holdout_df, tta=True):
    """Average the logits of the given fold models on the holdout images.

    Each fold model uses the metadata preprocessor fitted on its own training folds.
    """
    _, valid_tf = make_transforms(config['size'], config['augmentation'])
    fold_logits = []
    for fold in folds:
        x_train, x_holdout = fit_metadata(dev_df[dev_df.fold != fold], holdout_df)
        model = build_model(x_train.shape[1] if config['metadata'] else 0, config['dropout'],
                            pretrained=False)
        model.load_state_dict(torch.load(RUNS_DIR / run_slug(config, fold) / 'best.pt',
                                         map_location=DEVICE, weights_only=True))
        loader = make_loader(MelanomaDataset(holdout_df, DATA_DIR / config['variant'],
                                             valid_tf, x_holdout), EVAL_BATCH_SIZE, shuffle=False)
        _, logits, _ = predict(model, loader, tta=tta)
        fold_logits.append(logits)
        del model, loader
    return np.mean(fold_logits, axis=0)


def artifact_scores(image_name):
    """Heuristic artifact proxies (not validated).

    Hair: share of pixels with a strong black-hat response (thin dark structures; dark lesion
    borders also respond). Corners: mean brightness of the four corners (dermatoscope vignetting).
    """
    gray = cv2.cvtColor(cv2.imread(str(DATA_DIR / 'square_384' / f'{image_name}.jpg')),
                        cv2.COLOR_BGR2GRAY)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17)))
    edge = gray.shape[0] // 8
    corners = [gray[:edge, :edge], gray[:edge, -edge:], gray[-edge:, :edge], gray[-edge:, -edge:]]
    return float((blackhat > 15).mean()), float(np.mean([corner.mean() for corner in corners]))
