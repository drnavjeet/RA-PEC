import numpy as np
import pandas as pd

def fit_spatial_prior(train_df: pd.DataFrame, lat_bins: int = 20, lon_bins: int = 20, alpha: float = 20.0):
    lat_edges = np.linspace(train_df["lat"].min(), train_df["lat"].max(), lat_bins + 1)
    lon_edges = np.linspace(train_df["lon"].min(), train_df["lon"].max(), lon_bins + 1)
    global_rate = float(train_df["hotspot"].mean())

    lat_idx = np.clip(np.digitize(train_df["lat"], lat_edges) - 1, 0, lat_bins - 1)
    lon_idx = np.clip(np.digitize(train_df["lon"], lon_edges) - 1, 0, lon_bins - 1)

    table = {}
    for i, j, y in zip(lat_idx, lon_idx, train_df["hotspot"].to_numpy()):
        key = (int(i), int(j))
        if key not in table:
            table[key] = {"n": 0, "p": 0}
        table[key]["n"] += 1
        table[key]["p"] += int(y)

    risk_map = {}
    for key, stats in table.items():
        risk_map[key] = (stats["p"] + alpha * global_rate) / (stats["n"] + alpha)

    return {
        "lat_edges": lat_edges.tolist(),
        "lon_edges": lon_edges.tolist(),
        "risk_map": {f"{k[0]}_{k[1]}": v for k, v in risk_map.items()},
        "global_rate": global_rate,
        "lat_bins": lat_bins,
        "lon_bins": lon_bins,
    }

def apply_spatial_prior(df: pd.DataFrame, prior: dict):
    lat_edges = np.array(prior["lat_edges"], dtype=float)
    lon_edges = np.array(prior["lon_edges"], dtype=float)
    lat_bins = int(prior["lat_bins"])
    lon_bins = int(prior["lon_bins"])
    global_rate = float(prior["global_rate"])
    risk_map = prior["risk_map"]

    lat_idx = np.clip(np.digitize(df["lat"], lat_edges) - 1, 0, lat_bins - 1)
    lon_idx = np.clip(np.digitize(df["lon"], lon_edges) - 1, 0, lon_bins - 1)

    out = []
    for i, j in zip(lat_idx, lon_idx):
        out.append(risk_map.get(f"{int(i)}_{int(j)}", global_rate))
    return np.array(out, dtype=float)
