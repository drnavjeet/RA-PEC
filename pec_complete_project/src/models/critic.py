import numpy as np

def planner_uncertainty(prob):
    prob = np.asarray(prob, dtype=float)
    return 1.0 - np.abs(2.0 * prob - 1.0)

def route_by_uncertainty(prob, budget: float):
    uncertainty = planner_uncertainty(prob)
    threshold = float(np.quantile(uncertainty, 1.0 - budget))
    return uncertainty >= threshold, threshold

def critic_decision(prob, contextual_risk, th_main: float, th_relaxed: float, risk_th: float):
    prob = np.asarray(prob, dtype=float)
    contextual_risk = np.asarray(contextual_risk, dtype=float)
    return ((prob >= th_main) | ((contextual_risk >= risk_th) & (prob >= th_relaxed))).astype(int)
