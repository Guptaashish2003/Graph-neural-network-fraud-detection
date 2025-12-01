import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)
import matplotlib.pyplot as plt


def get_metrics(pred, pred_proba, labels, mask, out_dir):
    """
    Compute classification metrics for masked nodes.
    """

    os.makedirs(out_dir, exist_ok=True)

    labels = labels[np.where(mask)]
    pred = pred[np.where(mask)]
    pred_proba = pred_proba[np.where(mask)]

    # Accuracy
    acc = (pred == labels).mean()

    # Basic counts
    tp = np.sum((pred == 1) & (labels == 1))
    fp = np.sum((pred == 1) & (labels == 0))
    fn = np.sum((pred == 0) & (labels == 1))
    tn = np.sum((pred == 0) & (labels == 0))

    # Precision, Recall, F1
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    # AUC metrics
    fpr, tpr, _ = roc_curve(labels, pred_proba)
    roc_auc = auc(fpr, tpr)

    prc, rec, _ = precision_recall_curve(labels, pred_proba)
    pr_auc = auc(rec, prc)
    ap = average_precision_score(labels, pred_proba)

    # Save plots
    save_roc_curve(fpr, tpr, roc_auc, os.path.join(out_dir, "roc_curve.png"))
    save_pr_curve(prc, rec, pr_auc, ap, os.path.join(out_dir, "pr_curve.png"))

    # Confusion matrix dataframe
    cm = pd.DataFrame(
        [[tp, fp], [fn, tn]],
        index=["predicted_positive", "predicted_negative"],
        columns=["actual_positive", "actual_negative"]
    )

    cm.to_csv(os.path.join(out_dir, "confusion_matrix.csv"), index=True)

    return acc, f1, precision, recall, roc_auc, pr_auc, ap


def save_roc_curve(fpr, tpr, roc_auc, filename):
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
