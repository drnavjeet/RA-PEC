import numpy as np
from src.utils.metrics import classification_metrics

def evaluate_bundle(y_true, planner_prob, specialist_prob, combined_prob, final_pred, planner_th, specialist_th, combined_th):
    out = {
        "planner": classification_metrics(y_true, planner_prob, planner_th),
        "specialist": classification_metrics(y_true, specialist_prob, specialist_th),
        "pec_no_critic": classification_metrics(y_true, combined_prob, combined_th),
    }
    # final_pred is already binarized by critic logic
    pred = np.asarray(final_pred, dtype=int)
    y_true = np.asarray(y_true, dtype=int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    out["pec_full"] = {
        "accuracy": float((pred == y_true).mean()),
        "precision": float(tp / max(tp + fp, 1)),
        "recall": float(tp / max(tp + fn, 1)),
        "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "false_alarm_rate": float(fp / max(fp + tn, 1)),
        "miss_rate": float(fn / max(fn + tp, 1)),
    }
    return out
