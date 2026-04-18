import lightgbm as lgb

def build_planner(scale_pos_weight: float, params: dict):
    params = dict(params)
    params.setdefault("objective", "binary")
    params.setdefault("n_jobs", 2)
    params.setdefault("verbosity", -1)
    params["scale_pos_weight"] = scale_pos_weight
    return lgb.LGBMClassifier(**params)
