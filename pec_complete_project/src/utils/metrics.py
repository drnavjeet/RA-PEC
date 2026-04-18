import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, average_precision_score, confusion_matrix

def classification_metrics(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "false_alarm_rate": float(fp / max(fp + tn, 1)),
        "miss_rate": float(fn / max(fn + tp, 1)),
        "predicted_positive": int(pred.sum()),
    }

def best_f1_threshold(y_true, prob):
    best = None
    for th in np.linspace(0.01, 0.99, 99):
        row = classification_metrics(y_true, prob, th)
        if best is None or row["f1"] > best["f1"]:
            best = row
    return best
