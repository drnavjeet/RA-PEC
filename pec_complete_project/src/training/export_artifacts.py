import csv
from pathlib import Path
from src.utils.io import ensure_dir, save_json

def export_metrics_csv(path, rows):
    ensure_dir(Path(path).parent)
    if not rows:
        return
    headers = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

def export_run(output_dir, config, thresholds, metrics_rows):
    output_dir = Path(output_dir)
    ensure_dir(output_dir)
    save_json(output_dir / "resolved_config.json", config)
    save_json(output_dir / "thresholds.json", thresholds)
    export_metrics_csv(output_dir / "metrics.csv", metrics_rows)
