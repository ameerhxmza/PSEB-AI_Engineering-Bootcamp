"""Unit tests for src/data_utils.py."""

import numpy as np
import pandas as pd
import pytest

from src.data_utils import (
    EXPECTED_PIXEL_COLS,
    clean_dataframe,
    make_train_val_split,
    normalize_pixels,
    remap_labels,
    to_images,
    validate_dataframe,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Create a tiny 5-row DataFrame with valid schema."""
    rng = np.random.default_rng(42)
    data = {"label": [0, 1, 8, 10, 24]}
    for i, col in enumerate(EXPECTED_PIXEL_COLS):
        data[col] = rng.integers(0, 256, size=5)
    return pd.DataFrame(data)


def test_validate_dataframe_valid(sample_df: pd.DataFrame) -> None:
    report = validate_dataframe(sample_df)
    assert report["row_count"] == 5
    assert report["missing_values"] == 0
    assert report["duplicate_rows"] == 0
    assert report["labels"] == [0, 1, 8, 10, 24]
    assert 0 <= report["min_pixel"] <= report["max_pixel"] <= 255


def test_validate_dataframe_wrong_pixel_count_raises(sample_df: pd.DataFrame) -> None:
    bad_df = sample_df.drop(columns=["pixel784"])
    with pytest.raises(ValueError, match="784"):
        validate_dataframe(bad_df)


def test_validate_dataframe_missing_label_raises(sample_df: pd.DataFrame) -> None:
    bad_df = sample_df.drop(columns=["label"])
    with pytest.raises(ValueError, match="label"):
        validate_dataframe(bad_df)


def test_clean_dataframe_removes_duplicates_nans_and_bad_labels(
    sample_df: pd.DataFrame,
) -> None:
    # Add a duplicate row, an impossible label (9 = J, 25 = Z), and a NaN row.
    dup = sample_df.iloc[[0]].copy()
    bad_j = sample_df.iloc[[1]].copy()
    bad_j["label"] = 9
    bad_z = sample_df.iloc[[2]].copy()
    bad_z["label"] = 25
    nan_row = sample_df.iloc[[3]].copy()
    nan_row["pixel1"] = np.nan

    dirty = pd.concat([sample_df, dup, bad_j, bad_z, nan_row], ignore_index=True)
    cleaned = clean_dataframe(dirty)
    assert len(cleaned) == 5
    assert 9 not in cleaned["label"].values
    assert 25 not in cleaned["label"].values
    assert cleaned.isna().sum().sum() == 0


@pytest.mark.parametrize(
    "orig,expected",
    [
        (0, 0),    # A -> 0
        (8, 8),    # I -> 8 (just before missing J=9)
        (10, 9),   # K -> 9 (just after missing J=9)
        (24, 23),  # Y -> 23
    ],
)
def test_remap_labels_contiguous_around_missing_letter(orig: int, expected: int) -> None:
    mapped = remap_labels([orig])
    assert mapped[0] == expected


@pytest.mark.parametrize("bad_label", [-1, 9, 25, 99])
def test_remap_labels_unknown_raises(bad_label: int) -> None:
    with pytest.raises(ValueError, match="Unknown label"):
        remap_labels([0, bad_label])


def test_normalize_pixels_dtype_and_range() -> None:
    raw = np.array([[0, 128, 255]], dtype=np.uint8)
    norm = normalize_pixels(raw)
    assert norm.dtype == np.float32
    assert norm.min() >= 0.0
    assert norm.max() <= 1.0
    np.testing.assert_allclose(norm, [[0.0, 128.0 / 255.0, 1.0]], atol=1e-6)


def test_to_images_shape() -> None:
    flat = np.zeros((6, 784), dtype=np.float32)
    imgs = to_images(flat)
    assert imgs.shape == (6, 28, 28, 1)


def test_make_train_val_split_disjoint_and_stratified() -> None:
    # 4 classes, 10 samples each -> 40 samples total; encode row index in col 0 to check disjointness.
    n_classes = 4
    n_per_class = 10
    X = np.arange(n_classes * n_per_class * 784, dtype=np.float32).reshape(-1, 784)
    y = np.repeat(np.arange(n_classes), n_per_class)

    X_train, X_val, y_train, y_val = make_train_val_split(X, y, val_size=0.2, seed=42)

    assert len(X_train) == 32
    assert len(X_val) == 8
    assert set(X_train[:, 0].tolist()).isdisjoint(set(X_val[:, 0].tolist()))
    assert set(y_train.tolist()) == set(range(n_classes))
    assert set(y_val.tolist()) == set(range(n_classes))
