from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLS = [
    "lat", "lon", "lat2", "lon2", "lat_lon",
    "sin_lat", "cos_lat", "sin_lon", "cos_lon"
]

@dataclass
class SplitBundle:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame

def load_raw_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=["lat", "lon", "emission"])
    df["row_id"] = np.arange(len(df))
    return engineer_features(df)

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["hotspot"] = (out["emission"] > 0).astype(int)
    lat_rad = np.deg2rad(out["lat"].to_numpy())
    lon_rad = np.deg2rad(out["lon"].to_numpy())
    out["lat2"] = out["lat"] ** 2
    out["lon2"] = out["lon"] ** 2
    out["lat_lon"] = out["lat"] * out["lon"]
    out["sin_lat"] = np.sin(lat_rad)
    out["cos_lat"] = np.cos(lat_rad)
    out["sin_lon"] = np.sin(lon_rad)
    out["cos_lon"] = np.cos(lon_rad)
    return out

def make_splits(df: pd.DataFrame, seed: int = 42) -> SplitBundle:
    idx = np.arange(len(df))
    y = df["hotspot"].to_numpy(dtype=int)
    train_idx, temp_idx = train_test_split(
        idx, test_size=0.30, random_state=seed, stratify=y
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=seed, stratify=y[temp_idx]
    )
    return SplitBundle(
        train_df=df.iloc[train_idx].copy(),
        val_df=df.iloc[val_idx].copy(),
        test_df=df.iloc[test_idx].copy(),
    )
