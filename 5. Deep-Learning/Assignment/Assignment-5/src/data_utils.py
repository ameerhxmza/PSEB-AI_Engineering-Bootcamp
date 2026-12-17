"""ETL and preprocessing utilities for Sign Language MNIST."""

from __future__ import annotations

import string
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Sign Language MNIST covers A-Y (0-24) excluding J (9), which requires motion.
VALID_LABELS: list[int] = [i for i in range(25) if i != 9]
LABEL_TO_IDX: dict[int, int] = {lbl: idx for idx, lbl in enumerate(VALID_LABELS)}
IDX_TO_LETTER: dict[int, str] = {
    idx: string.ascii_uppercase[lbl] for idx, lbl in enumerate(VALID_LABELS)
}
EXPECTED_PIXEL_COLS: list[str] = [f"pixel{i}" for i in range(1, 785)]


def load_csv(path: str) -> pd.DataFrame:
    """Read one CSV file into a pandas DataFrame."""
    return pd.read_csv(path)


def _get_pixel_columns(df: pd.DataFrame) -> list[str]:
    """Return pixel columns in canonical order if present."""
    return [col for col in df.columns if col != "label"]


def validate_dataframe(df: pd.DataFrame) -> dict[str, object]:
    """Validate schema and return summary statistics for a Sign Language MNIST DataFrame.

    Raises ValueError if the 'label' column is missing or there are not
    exactly 784 pixel columns.
    """
    if "label" not in df.columns:
        raise ValueError("Missing required 'label' column.")

    pixel_cols = _get_pixel_columns(df)
    if len(pixel_cols) != 784 or not all(c.startswith("pixel") for c in pixel_cols):
        raise ValueError(
            f"Expected exactly 784 pixel columns, found {len(pixel_cols)}."
        )

    pixels = df[pixel_cols]
    return {
        "row_count": int(len(df)),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "min_pixel": float(np.nanmin(pixels.to_numpy())) if len(df) > 0 else np.nan,
        "max_pixel": float(np.nanmax(pixels.to_numpy())) if len(df) > 0 else np.nan,
        "labels": sorted(int(x) for x in df["label"].dropna().unique()),
    }


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Drop missing values, duplicate rows, and rows with impossible labels."""
    cleaned = df.dropna().drop_duplicates()
    cleaned = cleaned[cleaned["label"].isin(VALID_LABELS)]
    return cleaned.reset_index(drop=True)


def remap_labels(labels) -> np.ndarray:
    """Convert original ASL labels (0..24 excluding 9) to contiguous 0..23 indices.

    Raises ValueError if any unknown label is encountered.
    """
    arr = np.asarray(labels, dtype=np.int64)
    unknown = set(np.unique(arr).tolist()) - set(LABEL_TO_IDX.keys())
    if unknown:
        raise ValueError(f"Unknown label(s) found: {sorted(unknown)}")
    return np.array([LABEL_TO_IDX[int(v)] for v in arr], dtype=np.int64)


def normalize_pixels(x) -> np.ndarray:
    """Scale pixel values from 0-255 to 0-1 as float32."""
    arr = np.asarray(x, dtype=np.float32)
    return arr / np.float32(255.0)


def to_images(x) -> np.ndarray:
    """Reshape flat rows of 784 values into (n, 28, 28, 1) images."""
    arr = np.asarray(x)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != 784:
        raise ValueError(f"Expected 784 features per row, got {arr.shape[1]}.")
    return arr.reshape(-1, 28, 28, 1)


def make_train_val_split(
    X: np.ndarray,
    y: np.ndarray,
    val_size: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train/validation split."""
    return train_test_split(
        X,
        y,
        test_size=val_size,
        random_state=seed,
        stratify=y,
    )
