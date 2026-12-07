"""Metadata preprocessing, image transforms, the PyTorch Dataset and DataLoader factory."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import IMAGENET_MEAN, IMAGENET_STD, NUM_WORKERS, SEED

METADATA_FIELDS = ['age_approx', 'sex', 'anatom_site_general_challenge']


def fit_metadata(train_frame, *other_frames):
    """Fit the metadata preprocessor on training patients only, then transform the others.

    Age is median-imputed and standardized; sex and site are one-hot encoded with an
    explicit 'unknown' category.
    """
    preprocessor = ColumnTransformer([
        ('numeric', Pipeline([('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
                              ('scale', StandardScaler())]), ['age_approx']),
        ('category', Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
                               ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]),
         ['sex', 'anatom_site_general_challenge']),
    ])
    outputs = [preprocessor.fit_transform(train_frame[METADATA_FIELDS])]
    outputs += [preprocessor.transform(other[METADATA_FIELDS]) for other in other_frames]
    return [matrix.astype(np.float32) for matrix in outputs]


def make_transforms(size, augmentation):
    """Return (training, evaluation) transforms. 'standard' is the Milestone C augmentation."""
    if augmentation == 'standard':
        train_aug = [transforms.RandomHorizontalFlip(p=0.5), transforms.RandomVerticalFlip(p=0.5),
                     transforms.RandomRotation(degrees=15),
                     transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08, hue=0.02)]
    elif augmentation == 'strong':
        train_aug = [transforms.RandomHorizontalFlip(p=0.5), transforms.RandomVerticalFlip(p=0.5),
                     transforms.RandomAffine(degrees=30, translate=(0.05, 0.05), scale=(0.9, 1.1)),
                     transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.15, hue=0.03)]
    else:
        raise ValueError(augmentation)
    finish = [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return (transforms.Compose([transforms.Resize((size, size)), *train_aug, *finish]),
            transforms.Compose([transforms.Resize((size, size)), *finish]))


class MelanomaDataset(Dataset):
    """Return (image, metadata, label). The image-only model ignores the metadata."""

    def __init__(self, frame, image_dir, transform, metadata):
        assert len(frame) == len(metadata)
        self.paths = [str(Path(image_dir) / f'{name}.jpg') for name in frame['image_name']]
        self.labels = frame['target'].to_numpy(dtype=np.float32)
        self.metadata = metadata
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            tensor = self.transform(image.convert('RGB'))
        return tensor, torch.from_numpy(self.metadata[index]), torch.tensor(self.labels[index])


def make_loader(dataset, batch_size, shuffle, drop_last=False, seed=SEED):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                      num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=True,
                      prefetch_factor=4, multiprocessing_context='fork',
                      generator=torch.Generator().manual_seed(seed))
