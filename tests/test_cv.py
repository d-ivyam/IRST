import numpy as np
import pytest

from src.cv import inner_split, make_folds


def test_folds_cover_all_items_once_and_are_balanced():
    folds = make_folds(298, 5, seed=0)
    assert folds.shape == (298,)
    counts = np.bincount(folds)
    assert counts.sum() == 298 and counts.max() - counts.min() <= 1
    assert np.array_equal(folds, make_folds(298, 5, seed=0))
    assert not np.array_equal(folds, make_folds(298, 5, seed=1))


def test_inner_split_is_disjoint_and_complete():
    indices = np.arange(10, 50)
    train, val = inner_split(indices, 0.3, seed=0)
    assert len(val) == 12
    assert set(train).isdisjoint(val)
    assert sorted(set(train) | set(val)) == list(indices)


def test_bad_arguments():
    with pytest.raises(ValueError):
        make_folds(3, 5, seed=0)
    with pytest.raises(ValueError):
        inner_split(np.arange(5), 1.0, seed=0)


def test_select_cutoff_falls_back_when_margin_unreachable():
    from cross_validate import select_cutoff

    rows = [{"threshold": 0.2, "Pd": 0.94, "Fa_x1e6": 50.0},
            {"threshold": 0.5, "Pd": 0.94, "Fa_x1e6": 20.0},
            {"threshold": 0.8, "Pd": 0.90, "Fa_x1e6": 5.0}]
    assert select_cutoff(rows) == (0.5, True)
    rows.append({"threshold": 0.1, "Pd": 0.97, "Fa_x1e6": 80.0})
    assert select_cutoff(rows) == (0.1, False)


def test_group_kfold_keeps_groups_together_and_balances():
    from src.cv import group_kfold

    groups = np.array([0, 0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 7, 8, 9])
    folds = group_kfold(groups, 3, seed=0)
    for g in np.unique(groups):
        assert len(set(folds[groups == g])) == 1
    counts = np.bincount(folds, minlength=3)
    assert counts.max() - counts.min() <= 1
    assert np.array_equal(folds, group_kfold(groups, 3, seed=0))
    with pytest.raises(ValueError):
        group_kfold(np.array([0, 0, 1]), 3, seed=0)


def test_inner_group_split_keeps_groups_together():
    from src.cv import inner_group_split

    indices = np.arange(100, 120)
    groups = np.repeat(np.arange(10), 2)
    train, val = inner_group_split(indices, groups, 0.3, seed=0)
    assert set(train).isdisjoint(val) and len(train) + len(val) == 20
    assert len(val) >= 6
    group_of = dict(zip(indices, groups))
    assert {group_of[i] for i in train}.isdisjoint({group_of[i] for i in val})
