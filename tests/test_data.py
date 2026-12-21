"""Dataset, split and augmentation on a tiny synthetic PSMAReg-like folder."""

import torch

from psmareg.data import build_datasets, split_subjects

from conftest import SHAPE, SUBJECTS


def test_split_is_subject_level_and_deterministic():
    tr, va = split_subjects(SUBJECTS * 2, 0.2, 42)
    assert len(va) == 2 and not set(tr) & set(va) and sorted(tr + va) == SUBJECTS
    assert split_subjects(SUBJECTS, 0.2, 42) == (tr, va)


def test_sample_keys_and_types(data_cfg):
    train, val = build_datasets(data_cfg, lesion_masks=True)
    assert (len(train), len(val)) == (8, 2)
    s = val[0]
    assert s["fixed_ct"].shape == (1, *SHAPE) and s["fixed_ct"].dtype == torch.float32
    assert 0 <= s["moving_ct"].min() and s["moving_ct"].max() <= 1
    assert s["fixed_ct_label"].dtype == torch.int64
    assert set(torch.unique(s["lesion_mask"]).tolist()) <= {0.0, 1.0}


def test_augmented_sample_keeps_shapes_and_types(data_cfg):
    data_cfg.augmentation.elastic_prob = 1.0
    train, _ = build_datasets(data_cfg, lesion_masks=True)
    s = train[0]
    for k in ("fixed_ct", "moving_ct", "lesion_mask", "moving_lesion_mask"):
        assert s[k].shape == (1, *SHAPE) and s[k].dtype == torch.float32 and type(s[k]) is torch.Tensor
    assert s["moving_ct_label"].dtype == torch.int64


def test_train_on_all_subjects(data_cfg):
    data_cfg.train_on_all_subjects = True
    train, val = build_datasets(data_cfg)
    assert (len(train), len(val)) == (10, 2)
