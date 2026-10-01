"""
Evaluation Metrics Module for RBSD Pipeline.
Implements RMSE, MAE, R2, NSE (Nash-Sutcliffe Efficiency), and KGE (Kling-Gupta Efficiency).
"""

from typing import Dict, Any, Union
import numpy as np


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Coefficient of Determination (R^2).
    Can be negative in out-of-sample / blocked cross-validation.
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0.0:
        return 0.0
    return float(1.0 - (ss_res / ss_tot))


def compute_nse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Nash-Sutcliffe Efficiency (NSE).
    Widely used in agrometeorology and eco-hydrology.
    Range: (-inf, 1], with 1 being optimal.
    """
    return compute_r2(y_true, y_pred)


def compute_kge(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Kling-Gupta Efficiency (KGE; Gupta et al., 2009).
    Decomposes performance into correlation, variability ratio, and bias ratio:
    KGE = 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2)
    where:
      r = Pearson correlation coefficient
      alpha = std(y_pred) / std(y_true)
      beta = mean(y_pred) / mean(y_true)
    """
    std_true = np.std(y_true)
    std_pred = np.std(y_pred)
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    
    if std_true == 0.0 or std_pred == 0.0:
        r = 0.0
        alpha = 1.0 if std_true == std_pred else 0.0
    else:
        cov = np.cov(y_true, y_pred)[0, 1]
        r = cov / (std_true * std_pred)
        r = float(np.clip(r, -1.0, 1.0))
        alpha = float(std_pred / std_true)
        
    beta = float(mean_pred / mean_true) if mean_true != 0.0 else 1.0
    
    ed = np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)
    return float(1.0 - ed)


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate standard benchmark suite of regression metrics."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    
    return {
        "rmse": round(compute_rmse(y_t, y_p), 4),
        "mae": round(compute_mae(y_t, y_p), 4),
        "r2": round(compute_r2(y_t, y_p), 4),
        "nse": round(compute_nse(y_t, y_p), 4),
        "kge": round(compute_kge(y_t, y_p), 4),
    }
