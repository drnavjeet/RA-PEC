import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.utils.seed import set_seed
from src.utils.metrics import best_f1_threshold
from src.utils.io import save_json, ensure_dir
from src.data.india_pilot import load_raw_csv, make_splits, FEATURE_COLS
from src.features.contextual_risk import fit_spatial_prior, apply_spatial_prior
from src.models.planner_lgbm import build_planner
from src.models.specialist_ft import train_specialist, TabDataset, predict_prob
from src.models.critic import route_by_uncertainty, critic_decision
from src.training.evaluate import evaluate_bundle
from src.training.export_artifacts import export_metrics_csv

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    set_seed(int(cfg.get("seed", 42)))

    root = Path(__file__).resolve().parents[2]
    raw_csv = root / cfg["dataset"]["raw_csv"]
    out_root = root / cfg["output"]["root"]
    ensure_dir(out_root)

    df = load_raw_csv(str(raw_csv))
    splits = make_splits(df, seed=int(cfg.get("seed", 42)))

    train_df = splits.train_df.copy()
    val_df = splits.val_df.copy()
    test_df = splits.test_df.copy()

    X_train = train_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_train = train_df["hotspot"].to_numpy(dtype=np.int64)
    X_val = val_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_val = val_df["hotspot"].to_numpy(dtype=np.int64)
    X_test = test_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_test = test_df["hotspot"].to_numpy(dtype=np.int64)

    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    planner = build_planner(scale_pos_weight=scale_pos_weight, params=cfg["planner"]["params"])
    planner.fit(X_train, y_train)

    p_val_planner = planner.predict_proba(X_val)[:, 1]
    p_test_planner = planner.predict_proba(X_test)[:, 1]
    planner_best = best_f1_threshold(y_val, p_val_planner)

    prior = fit_spatial_prior(train_df)
    risk_val = apply_spatial_prior(val_df, prior)
    risk_test = apply_spatial_prior(test_df, prior)

    specialist, scaler, device = train_specialist(
        X_train, y_train, X_val, y_val,
        cfg["specialist"]["params"],
        scale_pos_weight=scale_pos_weight,
        seed=int(cfg.get("seed", 42)),
    )

    val_loader = __import__("torch").utils.data.DataLoader(TabDataset(scaler.transform(X_val), y_val), batch_size=1024, shuffle=False)
    test_loader = __import__("torch").utils.data.DataLoader(TabDataset(scaler.transform(X_test), y_test), batch_size=1024, shuffle=False)
    p_val_specialist = predict_prob(specialist, val_loader, device)
    p_test_specialist = predict_prob(specialist, test_loader, device)
    specialist_best = best_f1_threshold(y_val, p_val_specialist)

    best_cfg = None
    for budget in cfg["routing"]["route_budget_grid"]:
        routed_val, uncertainty_th = route_by_uncertainty(p_val_planner, float(budget))
        combined_val = np.where(routed_val, p_val_specialist, p_val_planner)

        for th_main in cfg["critic"]["th_main_grid"]:
            for th_relaxed in cfg["critic"]["th_relaxed_grid"]:
                for risk_th in cfg["critic"]["risk_th_grid"]:
                    pred_val = critic_decision(combined_val, risk_val, float(th_main), float(th_relaxed), float(risk_th))
                    tp = int(((pred_val == 1) & (y_val == 1)).sum())
                    fp = int(((pred_val == 1) & (y_val == 0)).sum())
                    fn = int(((pred_val == 0) & (y_val == 1)).sum())
                    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
                    score = f1 - 0.05 * float(routed_val.mean())
                    if best_cfg is None or score > best_cfg["score"]:
                        best_cfg = {
                            "score": float(score),
                            "route_budget": float(budget),
                            "uncertainty_threshold": float(uncertainty_th),
                            "th_main": float(th_main),
                            "th_relaxed": float(th_relaxed),
                            "risk_th": float(risk_th),
                        }

    routed_test, _ = route_by_uncertainty(p_test_planner, best_cfg["route_budget"])
    combined_test = np.where(routed_test, p_test_specialist, p_test_planner)
    final_test_pred = critic_decision(
        combined_test,
        risk_test,
        best_cfg["th_main"],
        best_cfg["th_relaxed"],
        best_cfg["risk_th"],
    )

    results = evaluate_bundle(
        y_true=y_test,
        planner_prob=p_test_planner,
        specialist_prob=p_test_specialist,
        combined_prob=combined_test,
        final_pred=final_test_pred,
        planner_th=planner_best["threshold"],
        specialist_th=specialist_best["threshold"],
        combined_th=best_cfg["th_main"],
    )

    rows = []
    rows.append({"model": "Planner-only LightGBM", **results["planner"], "routing_rate": 0.0})
    rows.append({"model": "Specialist-only FT", **results["specialist"], "routing_rate": 1.0})
    rows.append({"model": "PEC without Critic", **results["pec_no_critic"], "routing_rate": float(routed_test.mean())})
    rows.append({"model": "PEC full", **results["pec_full"], "routing_rate": float(routed_test.mean())})

    export_metrics_csv(out_root / "metrics.csv", rows)
    save_json(out_root / "thresholds.json", best_cfg)

    import pandas as pd
    pred_df = pd.DataFrame({
        "row_id": test_df["row_id"].to_numpy(),
        "lat": test_df["lat"].to_numpy(),
        "lon": test_df["lon"].to_numpy(),
        "emission": test_df["emission"].to_numpy(),
        "hotspot": y_test,
        "risk_prior": risk_test,
        "planner_prob": p_test_planner,
        "specialist_prob": p_test_specialist,
        "routed": routed_test.astype(int),
        "pec_prob_no_critic": combined_test,
        "pec_final_pred": final_test_pred,
    })
    pred_df.to_csv(out_root / "test_predictions.csv", index=False)

    print(json.dumps({"output_root": str(out_root), "thresholds": best_cfg}, indent=2))

if __name__ == "__main__":
    main()
