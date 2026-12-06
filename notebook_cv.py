"""Shared UCLA evaluation for the playground notebooks."""

from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from tqdm.auto import tqdm


def run_epoch(model, batches, loss_fn, device, phase, optimizer=None):
    training = optimizer is not None
    model.train(training)
    losses, actual, predicted = [], [], []
    with torch.set_grad_enabled(training):
        for x, y in tqdm(batches, desc=phase, unit="batch", leave=False):
            scores = model(x.to(device))
            loss = loss_fn(scores, y.to(device))
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            losses.append(loss.item())
            actual.extend(y.tolist())
            predicted.extend(scores.argmax(1).tolist())
    return np.mean(losses), balanced_accuracy_score(actual, predicted), predicted


def cross_validate(make_model, loader, labels, epochs, lr, device):
    """Select epochs on inner validation data and predict each outer fold once."""
    labels = np.asarray(labels)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results, history = [], []
    predictions = np.full(len(labels), -1)

    for fold, (pool, test) in enumerate(folds.split(labels, labels), start=1):
        train, val = train_test_split(pool, test_size=0.2, stratify=labels[pool], random_state=42)
        torch.manual_seed(42 + fold)
        model = make_model().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        weights = torch.tensor(1 / np.bincount(labels[train]), dtype=torch.float32, device=device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
        best_score = -1
        bar = tqdm(range(1, epochs + 1), desc=f"Fold {fold}/5", unit="epoch")
        for epoch in bar:
            tr_loss, tr_acc, _ = run_epoch(model, loader(train, shuffle=True), loss_fn, device, "Train", optimizer)
            va_loss, va_acc, _ = run_epoch(model, loader(val), loss_fn, device, "Validate")
            history.append((fold, epoch, tr_loss, va_loss, tr_acc, va_acc))
            if va_acc > best_score:
                best_score, best_epoch = va_acc, epoch
                best_weights = deepcopy(model.state_dict())
            bar.set_postfix(loss=f"{tr_loss:.3f}", val_bal_acc=f"{va_acc:.1%}")

        model.load_state_dict(best_weights)
        _, score, fold_predictions = run_epoch(model, loader(test), loss_fn, device, "Test")
        predictions[test] = fold_predictions
        results.append((fold, len(test), best_epoch, score))

    curves = pd.DataFrame(history, columns=["Fold", "Epoch", "Train loss", "Validation loss",
                                            "Train accuracy", "Validation accuracy"])
    scores = pd.DataFrame(results, columns=["Fold", "Test participants", "Selected epoch", "Balanced accuracy"])
    return curves, scores.set_index("Fold"), predictions
