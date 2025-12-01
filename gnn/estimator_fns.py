# gnn/estimator_fns.py
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

def calc_metrics(y_true, y_pred, y_prob, mask):
    """
    y_true: 1D numpy array of true labels
    y_pred: 1D numpy array of predicted labels
    y_prob: 1D numpy array of predicted probability for positive class (or None)
    mask:   1D boolean mask to select test nodes
    Returns: dict with accuracy, f1, auc (auc = 0 if cannot compute)
    """
    mask = mask.astype(bool)
    if mask.sum() == 0:
        return {"acc": 0.0, "f1": 0.0, "auc": 0.0}

    yt = y_true[mask]
    yp = y_pred[mask]
    res = {}
    try:
        res["acc"] = accuracy_score(yt, yp)
    except Exception:
        res["acc"] = 0.0
    try:
        res["f1"] = f1_score(yt, yp, average="macro")
    except Exception:
        res["f1"] = 0.0
    try:
        if y_prob is not None:
            res["auc"] = roc_auc_score(yt, y_prob[mask])
        else:
            res["auc"] = 0.0
    except Exception:
        res["auc"] = 0.0
    return res
