"""Training loop, prediction with flip test-time augmentation, and resumable fold runs.

Each (configuration, fold) run trains with a frozen-backbone warm-up, then fine-tunes with
AdamW, cosine annealing, mixed precision and early stopping on validation ROC-AUC. A finished
run is saved to RUNS_DIR/<config>_fold<k>/ and loaded instead of retrained on a rerun.

Usage:  python -m src.train --config base_384 --fold 0 --manifest path/to/split_manifest.csv
"""
import argparse
import gc
import json
import shutil
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from .config import (ABLATION_CONFIGS, BACKBONE_LR, BATCH_SIZE, DATA_DIR, EVAL_BATCH_SIZE,
                     HEAD_LR, LOCAL_CHECKPOINT_DIR, MAX_HOURS_PER_RUN, MIN_LR, PATIENCE,
                     POS_WEIGHT_CAP, RUNS_DIR)
from .datasets import MelanomaDataset, fit_metadata, make_loader, make_transforms
from .model import build_model, set_backbone_trainable
from .utils import DEVICE, GPU_NAME, USE_AMP, set_seed, sigmoid


def to_device(images, metadata, labels):
    return (images.to(DEVICE, non_blocking=True, memory_format=torch.channels_last),
            metadata.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True))


def safe_metric(metric, y_true, y_score):
    """Return NaN instead of failing when a set contains only one class."""
    return float(metric(y_true, y_score)) if len(np.unique(y_true)) == 2 else float('nan')


def split_metrics(y_true, logits):
    probabilities = sigmoid(logits)
    return (safe_metric(roc_auc_score, y_true, probabilities),
            safe_metric(average_precision_score, y_true, probabilities))


def train_one_epoch(model, loader, optimizer, criterion, scaler, frozen):
    model.train()
    if frozen:
        model.backbone.eval()  # keeps frozen BatchNorm statistics fixed
    loss_sum, seen, skipped_batches = 0.0, 0, 0
    all_logits, all_labels = [], []
    start = time.time()
    for batch in loader:
        images, metadata, labels = to_device(*batch)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(DEVICE.type, enabled=USE_AMP):
            logits = model(images, metadata)
            loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            skipped_batches += 1
            continue
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.item() * len(labels)
        seen += len(labels)
        all_logits.append(logits.detach().float().cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    y_true, y_logits = np.concatenate(all_labels), np.concatenate(all_logits)
    return {'loss': loss_sum / seen, 'metrics': split_metrics(y_true, y_logits),
            'seen': seen, 'seconds': time.time() - start, 'skipped_batches': skipped_batches}


@torch.no_grad()
def predict(model, loader, criterion=None, tta=False):
    """Predict logits; with tta, average the logits of the original and three flipped views."""
    model.eval()
    views = [lambda x: x]
    if tta:
        views += [lambda x: x.flip(-1), lambda x: x.flip(-2), lambda x: x.flip(-1).flip(-2)]
    loss_sum, all_logits, all_labels = 0.0, [], []
    for batch in loader:
        images, metadata, labels = to_device(*batch)
        with torch.amp.autocast(DEVICE.type, enabled=USE_AMP):
            logits = torch.stack([model(view(images), metadata).float() for view in views]).mean(0)
        if criterion is not None:
            loss_sum += criterion(logits, labels).item() * len(labels)
        all_logits.append(logits.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
    y_true, y_logits = np.concatenate(all_labels), np.concatenate(all_logits)
    return y_true, y_logits, loss_sum / len(y_true)


def run_slug(config, fold):
    return f"{config['name']}_fold{fold}"


def load_run(slug):
    run_dir = RUNS_DIR / slug
    return {'summary': json.loads((run_dir / 'summary.json').read_text()),
            'history': pd.read_csv(run_dir / 'history.csv'),
            'predictions': pd.read_csv(run_dir / 'val_predictions.csv')}


def run_experiment(config, fold, dev_df):
    """Train one configuration on one fold of dev_df; a finished run is loaded instead."""
    slug = run_slug(config, fold)
    run_dir = RUNS_DIR / slug
    if (run_dir / 'summary.json').is_file():
        print(f'[{slug}] already complete; loading saved results', flush=True)
        return load_run(slug)
    run_dir.mkdir(parents=True, exist_ok=True)
    LOCAL_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed()

    train_frame = dev_df[dev_df.fold != fold].reset_index(drop=True)
    val_frame = dev_df[dev_df.fold == fold].reset_index(drop=True)
    x_train, x_val = fit_metadata(train_frame, val_frame)
    n_meta = x_train.shape[1] if config['metadata'] else 0
    train_tf, valid_tf = make_transforms(config['size'], config['augmentation'])
    image_dir = DATA_DIR / config['variant']
    train_loader = make_loader(MelanomaDataset(train_frame, image_dir, train_tf, x_train),
                               BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = make_loader(MelanomaDataset(val_frame, image_dir, valid_tf, x_val),
                             EVAL_BATCH_SIZE, shuffle=False)
    # Weight the rare melanoma class by the benign/melanoma ratio, capped at 20.
    n_positive = int(train_frame.target.sum())
    pos_weight = min((len(train_frame) - n_positive) / max(n_positive, 1), POS_WEIGHT_CAP)

    model = build_model(n_meta, config['dropout'])
    set_backbone_trainable(model, False)
    backbone_ids = {id(p) for p in model.backbone.parameters()}
    head_parameters = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW([
        {'params': head_parameters, 'lr': HEAD_LR},
        {'params': list(model.backbone.parameters()), 'lr': BACKBONE_LR},
    ], weight_decay=config['weight_decay'])
    max_epochs, warmup = config['max_epochs'], config['warmup_epochs']
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=MIN_LR)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=DEVICE))
    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)
    best_path = LOCAL_CHECKPOINT_DIR / f'{slug}.pt'

    rows, best_auc, best_epoch, epochs_without_gain, stop_reason = [], -np.inf, 0, 0, 'max_epochs'
    run_start = time.time()
    for epoch in range(1, max_epochs + 1):
        frozen = epoch <= warmup
        set_backbone_trainable(model, not frozen)
        if USE_AMP:
            torch.cuda.reset_peak_memory_stats()
        train_out = train_one_epoch(model, train_loader, optimizer, criterion, scaler, frozen)
        val_start = time.time()
        y_val, val_logits, val_loss = predict(model, val_loader, criterion)
        val_seconds = time.time() - val_start
        val_auc, val_ap = split_metrics(y_val, val_logits)
        train_auc, train_ap = train_out['metrics']
        scheduler.step()

        improved = val_auc > best_auc
        if improved:
            best_auc, best_epoch, epochs_without_gain = val_auc, epoch, 0
            torch.save(model.state_dict(), best_path)
        else:
            epochs_without_gain += 1
        rows.append({
            'run': slug, 'epoch': epoch, 'phase': 'frozen' if frozen else 'fine-tune',
            'train_loss': train_out['loss'], 'val_loss': val_loss,
            'train_roc_auc': train_auc, 'val_roc_auc': val_auc,
            'train_pr_auc': train_ap, 'val_pr_auc': val_ap,
            'train_seconds': train_out['seconds'], 'val_seconds': val_seconds,
            'train_images_per_second': train_out['seen'] / train_out['seconds'],
            'peak_vram_gb': torch.cuda.max_memory_allocated() / 1e9 if USE_AMP else 0.0,
            'skipped_batches': train_out['skipped_batches'], 'improved': improved,
        })
        print(f"[{slug}] epoch {epoch:02d}/{max_epochs} | val ROC-AUC {val_auc:.4f} | "
              f"{rows[-1]['train_images_per_second']:.0f} img/s{' | best' if improved else ''}",
              flush=True)
        if epochs_without_gain >= PATIENCE:
            stop_reason = f'early stopping after epoch {epoch}'
            break
        if time.time() - run_start > MAX_HOURS_PER_RUN * 3600:
            stop_reason = f'time budget reached after epoch {epoch}'
            break
    train_hours = (time.time() - run_start) / 3600

    # Out-of-fold predictions from the best epoch, with and without flip TTA.
    model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
    y_val, plain_logits, _ = predict(model, val_loader)
    _, tta_logits, _ = predict(model, val_loader, tta=True)
    pd.DataFrame({'image_name': val_frame.image_name, 'target': val_frame.target, 'fold': fold,
                  'logit': plain_logits, 'logit_tta': tta_logits}).to_csv(
        run_dir / 'val_predictions.csv', index=False)
    history = pd.DataFrame(rows)
    history.to_csv(run_dir / 'history.csv', index=False)
    shutil.copyfile(best_path, run_dir / 'best.pt')
    fine_tune = history[history.phase == 'fine-tune']
    summary = {
        'run': slug, 'config': config, 'fold': fold, 'gpu': GPU_NAME,
        'train_images': len(train_frame), 'val_images': len(val_frame),
        'pos_weight': pos_weight, 'n_meta': n_meta, 'best_epoch': best_epoch,
        'best_val_roc_auc': best_auc, 'val_roc_auc_tta': safe_metric(roc_auc_score, y_val, tta_logits),
        'epochs_run': len(rows), 'stop_reason': stop_reason, 'train_hours': train_hours,
        'fine_tune_images_per_second': float(fine_tune.train_images_per_second.mean())
        if len(fine_tune) else float('nan'),
        'peak_vram_gb': float(history.peak_vram_gb.max()),
    }
    (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2))  # written last = done
    del model, optimizer, scaler, train_loader, val_loader
    gc.collect()
    if USE_AMP:
        torch.cuda.empty_cache()
    return load_run(slug)


def main():
    from .splits import development_and_holdout

    parser = argparse.ArgumentParser(description='Train one configuration on one fold.')
    parser.add_argument('--config', choices=sorted(ABLATION_CONFIGS), default='base_384')
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--metadata', action='store_true', help='add the metadata branch')
    parser.add_argument('--manifest', required=True, help='Milestone C split_manifest.csv')
    args = parser.parse_args()

    config = dict(ABLATION_CONFIGS[args.config])
    if args.metadata:
        config.update(metadata=True, name=f"{config['name']}_meta")
    dev_df, _ = development_and_holdout(args.manifest)   # the holdout is not used here
    run = run_experiment(config, args.fold, dev_df)
    print(json.dumps(run['summary'], indent=2))


if __name__ == '__main__':
    main()
