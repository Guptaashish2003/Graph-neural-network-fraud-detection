import torch as th
from gnn.metrics import get_metrics
import numpy as np
import time
import os


def initial_record():
    print("Training started...\n")


def train_fg(
    model,
    optimizer,
    loss_fn,
    features,
    labels,
    g_train,
    g_test,
    test_mask,
    device,
    epochs,
    threshold,
    compute_metrics,
    output_dir="./output"
):
    os.makedirs(output_dir, exist_ok=True)

    model = model.to(device)
    features = features.to(device)
    labels = labels.to(device)
    test_mask = test_mask.to(device)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        # Forward pass
        logits = model(g_train, features)

        # Loss
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()

        # Predictions
        preds = logits.argmax(1).detach().cpu().numpy()
        probas = th.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()

        # Simple F1 (mask ignored)
        simple_f1 = (preds == labels.cpu().numpy()).mean()

        print(f"Epoch {epoch:04d} | Loss={loss.item():.4f} | Raw-F1={simple_f1:.4f}")

        # Full evaluation every few epochs
        if compute_metrics and (epoch % 5 == 0 or epoch == epochs - 1):
            acc, f1, precision, recall, roc_auc, pr_auc, ap = get_metrics(
                preds,
                probas,
                labels.cpu().numpy(),
                test_mask.cpu().numpy(),
                output_dir
            )

            print(
                f" → Metrics @ Epoch {epoch:04d}: "
                f"ACC={acc:.4f}, F1={f1:.4f}, P={precision:.4f}, R={recall:.4f}, "
                f"ROC-AUC={roc_auc:.4f}, PR-AUC={pr_auc:.4f}, AP={ap:.4f}"
            )

    return model, preds, probas
