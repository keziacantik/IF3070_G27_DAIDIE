import numpy as np


def _prepare(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true dan y_pred harus memiliki jumlah data yang sama")
    return y_true, y_pred


def mae(y_true, y_pred):
    """Mean Absolute Error."""
    y_true, y_pred = _prepare(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred):
    """Root Mean Squared Error (metrik penilaian Kaggle regresi)."""
    y_true, y_pred = _prepare(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def r2(y_true, y_pred):
    """Koefisien determinasi R^2 = 1 - SS_res / SS_tot."""
    y_true, y_pred = _prepare(y_true, y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
