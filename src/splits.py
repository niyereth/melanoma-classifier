"""Patient-level splits, cross-validation folds and duplicate removal.

The Milestone C manifest (split_manifest.csv) fixes which patients are in the holdout. The
five development folds use the same splitter and seed as the Milestone C inner split, so
fold 0 equals the Milestone C validation fold.
"""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import DATA_DIR, EXPECTED_SPLIT, N_FOLDS, SEED


def split_patient_groups(frame, seed=SEED):
    """Milestone B/C split function: 20% of patients to the holdout, then one inner fold."""
    frame = frame.dropna(subset=['image_name', 'target']).copy().reset_index(drop=True)
    frame['target'] = frame.target.astype(int)
    frame['split_group'] = frame.patient_id.astype('string')
    missing = frame['split_group'].isna()
    frame.loc[missing, 'split_group'] = ['unknown_row_' + str(i) for i in frame.index[missing]]
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    development_ix, holdout_ix = next(outer.split(frame, frame.target, groups=frame.split_group))
    development = frame.iloc[development_ix].copy().reset_index(drop=True)
    test = frame.iloc[holdout_ix].copy().reset_index(drop=True)
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + 1)
    train_ix, val_ix = next(inner.split(development, development.target,
                                        groups=development.split_group))
    return development.iloc[train_ix], development.iloc[val_ix], test


def load_frame(manifest_path, labels_path=DATA_DIR / 'labels.csv'):
    """Official labels joined with the Milestone C split, checked against the expected counts."""
    raw_df = pd.read_csv(labels_path)
    manifest = pd.read_csv(manifest_path)
    frame = raw_df.merge(manifest[['image_name', 'split', 'target']].rename(columns={'target': 'target_c'}),
                         on='image_name', how='left', validate='one_to_one')
    assert frame['split'].notna().all(), 'Some images are missing from the Milestone C manifest.'
    assert (frame['target'] == frame['target_c']).all(), 'Labels differ from Milestone C.'
    frame = frame.drop(columns='target_c')
    frame['target'] = frame['target'].astype(int)
    frame['split_group'] = frame.patient_id.astype('string')
    missing = frame['split_group'].isna()
    frame.loc[missing, 'split_group'] = ['unknown_row_' + str(i) for i in frame.index[missing]]
    actual = frame['split'].value_counts().to_dict()
    assert actual == EXPECTED_SPLIT, f'Split differs from Milestone C: {actual}'
    return frame


def assign_folds(frame):
    """Add a `fold` column (0-4) to development images; holdout images get -1."""
    development = frame[frame.split != 'holdout'].reset_index(drop=True)
    development['fold'] = -1
    inner = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED + 1)
    for fold, (_, val_ix) in enumerate(inner.split(development, development.target,
                                                   groups=development.split_group)):
        development.loc[val_ix, 'fold'] = fold
    frame = frame.copy()
    frame['fold'] = frame.image_name.map(dict(zip(development.image_name,
                                                  development.fold))).fillna(-1).astype(int)
    return frame


def deduplicate(frame, hashes, official_pairs):
    """Group duplicates (identical hashes or official ISIC pairs) and keep one image per group.

    A development copy is kept before a holdout copy, then the first image name, so no
    duplicate can link training data to the holdout.
    """
    parent = {name: name for name in frame.image_name}

    def find(name):
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    def union(first, second):
        root_a, root_b = find(first), find(second)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)

    for _, group in hashes.groupby('hash'):
        names = group.image_name.tolist()
        for other in names[1:]:
            union(names[0], other)
    for first, second in official_pairs[['image_name_1', 'image_name_2']].itertuples(index=False):
        if first in parent and second in parent:
            union(first, second)

    frame = frame.copy()
    frame['dup_group'] = frame.image_name.map(find)
    order = frame.assign(is_holdout=frame.split == 'holdout').sort_values(
        ['dup_group', 'is_holdout', 'image_name'])
    frame['keep'] = frame.image_name.isin(set(order.drop_duplicates('dup_group').image_name))
    return frame


def development_and_holdout(manifest_path):
    """Full data pipeline: returns the de-duplicated development set (with folds) and holdout."""
    frame = assign_folds(load_frame(manifest_path))
    frame = deduplicate(frame, pd.read_csv(DATA_DIR / 'image_hashes.csv'),
                        pd.read_csv(DATA_DIR / 'duplicates.csv'))
    dev_df = frame[(frame.split != 'holdout') & frame.keep].reset_index(drop=True)
    holdout_df = frame[(frame.split == 'holdout') & frame.keep].reset_index(drop=True)
    return dev_df, holdout_df
