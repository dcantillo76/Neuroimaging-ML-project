# -*- coding: utf-8 -*-
"""
Supervised 3D CNN classifier for the UCLA CNP LA5c T1 MRI dataset.

Architecture:
    MRI volume -> Shared Encoder -> 128-dimensional latent vector
    -> Four-class classifier

The Encoder and Classifier are imported directly from the project's
root models.py. No duplicate architecture is defined here.
"""

import sys
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


# ---------------------------------------------------------------------
# Shared model imports
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models import Encoder, Classifier


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

PROJECT_DIR = Path.home() / "ucla_mri"
DATA_DIR = PROJECT_ROOT / "data/raw/ucla-la5c-t1"
PROCESSED_DIR = PROJECT_ROOT / "data/preprocessed/v1/ucla"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_SHAPE = (96, 112, 96)
LATENT_DIM = 128
NUM_CLASSES = 4

BATCH_SIZE = 2
EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 10

RANDOM_SEED = 42
NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DIAGNOSIS_MAP = {
    "CONTROL": 0,
    "SCHZ": 1,
    "BIPOLAR": 2,
    "ADHD": 3,
}

CLASS_NAMES = [
    name
    for name, label in sorted(
        DIAGNOSIS_MAP.items(),
        key=lambda item: item[1],
    )
]


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------

def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed()

print("Training device:", DEVICE, flush=True)

if DEVICE.type == "cuda":
    print(
        "GPU:",
        torch.cuda.get_device_name(0),
        flush=True,
    )


# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------

class MRIDataset(Dataset):
    """Load preprocessed 3D MRI volumes and diagnosis labels."""

    def __init__(self, dataframe):
        self.dataframe = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]

        image = nib.load(
            str(row["image_path"])
        ).get_fdata(dtype=np.float32)

        image = np.nan_to_num(
            image,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        if image.shape != INPUT_SHAPE:
            raise ValueError(
                f"Unexpected MRI shape for "
                f"{row['participant_id']}: {image.shape}; "
                f"expected {INPUT_SHAPE}"
            )

        # (D, H, W) -> (1, D, H, W)
        image = torch.from_numpy(image).unsqueeze(0)

        label = torch.tensor(
            int(row["label"]),
            dtype=torch.long,
        )

        return image, label


# ---------------------------------------------------------------------
# Load participants and diagnosis labels
# ---------------------------------------------------------------------

def load_participants():

    participants_file = DATA_DIR / "participants.tsv"

    if not participants_file.is_file():
        raise FileNotFoundError(
            f"Could not find participants.tsv at "
            f"{participants_file}"
        )

    participants = pd.read_csv(
        participants_file,
        sep="\t",
    )

    required_columns = {
        "participant_id",
        "diagnosis",
    }

    missing_columns = (
        required_columns - set(participants.columns)
    )

    if missing_columns:
        raise ValueError(
            f"participants.tsv is missing columns: "
            f"{missing_columns}"
        )

    participants["image_path"] = (
        participants["participant_id"].apply(
            lambda participant_id: (
                PROCESSED_DIR
                / str(participant_id)
                / "t1.nii.gz"
            )
        )
    )

    participants = participants[
        participants["image_path"].apply(
            lambda path: path.is_file()
        )
    ].dropna(subset=["diagnosis"]).copy()

    participants["diagnosis"] = (
        participants["diagnosis"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    print(
        "\nAvailable diagnoses among participants "
        "with processed scans:"
    )

    print(
        participants["diagnosis"].value_counts(),
        flush=True,
    )

    participants = participants[
        participants["diagnosis"].isin(
            DIAGNOSIS_MAP
        )
    ].copy()

    participants["label"] = (
        participants["diagnosis"].map(
            DIAGNOSIS_MAP
        )
    )

    if participants.empty:
        raise ValueError(
            "No usable MRI scans were found."
        )

    observed_labels = set(
        participants["label"].unique()
    )

    expected_labels = set(range(NUM_CLASSES))

    if observed_labels != expected_labels:
        missing_labels = (
            expected_labels - observed_labels
        )

        missing_names = [
            CLASS_NAMES[label]
            for label in missing_labels
        ]

        raise ValueError(
            f"Missing diagnosis classes: {missing_names}"
        )

    print(
        "\nUsable MRI scans:",
        len(participants),
        flush=True,
    )

    print("Usable diagnosis counts:")
    print(
        participants["diagnosis"].value_counts(),
        flush=True,
    )

    return participants


# ---------------------------------------------------------------------
# Stratified train / validation / test split
# ---------------------------------------------------------------------

def create_data_loaders(participants):

    train_data, temp_data = train_test_split(
        participants,
        test_size=0.30,
        random_state=RANDOM_SEED,
        stratify=participants["label"],
    )

    val_data, test_data = train_test_split(
        temp_data,
        test_size=0.50,
        random_state=RANDOM_SEED,
        stratify=temp_data["label"],
    )

    train_loader = DataLoader(
        MRIDataset(train_data),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )

    val_loader = DataLoader(
        MRIDataset(val_data),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )

    test_loader = DataLoader(
        MRIDataset(test_data),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )

    print("\nSplit sizes:")
    print("Train:", len(train_data))
    print("Validation:", len(val_data))
    print("Test:", len(test_data), flush=True)

    return (
        train_data,
        train_loader,
        val_loader,
        test_loader,
    )


# ---------------------------------------------------------------------
# Class weighting
# ---------------------------------------------------------------------

def calculate_class_weights(train_data):

    counts = (
        train_data["label"]
        .value_counts()
        .reindex(
            range(NUM_CLASSES),
            fill_value=0,
        )
        .sort_index()
        .to_numpy()
    )

    if np.any(counts == 0):
        raise ValueError(
            f"At least one class is absent "
            f"from the training split: {counts}"
        )

    weights = len(train_data) / (
        NUM_CLASSES * counts.astype(np.float64)
    )

    print("\nTraining class counts:", counts)
    print("Class weights:", weights, flush=True)

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE,
    )


# ---------------------------------------------------------------------
# Training epoch
# ---------------------------------------------------------------------

def run_training_epoch(
    model,
    loader,
    criterion,
    optimizer,
):

    model.train()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    for images, labels in loader:

        images = images.to(
            DEVICE,
            non_blocking=True,
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True,
        )

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        total_loss += (
            loss.item() * labels.size(0)
        )

        predictions = logits.argmax(dim=1)

        all_predictions.extend(
            predictions.detach().cpu().numpy()
        )

        all_labels.extend(
            labels.detach().cpu().numpy()
        )

    average_loss = (
        total_loss / len(loader.dataset)
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0,
    )

    return average_loss, accuracy, macro_f1


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    for images, labels in loader:

        images = images.to(
            DEVICE,
            non_blocking=True,
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True,
        )

        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += (
            loss.item() * labels.size(0)
        )

        predictions = logits.argmax(dim=1)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )

    average_loss = (
        total_loss / len(loader.dataset)
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions,
    )

    balanced_accuracy = balanced_accuracy_score(
        all_labels,
        all_predictions,
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0,
    )

    return (
        average_loss,
        accuracy,
        balanced_accuracy,
        macro_f1,
        all_labels,
        all_predictions,
    )


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------

def main():

    participants = load_participants()

    (
        train_data,
        train_loader,
        val_loader,
        test_loader,
    ) = create_data_loaders(participants)

    # Classifier imports and uses the shared Encoder
    # defined in the root models.py.
    model = Classifier(
        input_shape=INPUT_SHAPE,
        latent_dim=LATENT_DIM,
        num_classes=NUM_CLASSES,
    ).to(DEVICE)

    print("\nShared classifier initialized.")

    print(
        "Encoder feature shape:",
        model.encoder.feature_shape,
    )

    print("Latent dimension:", LATENT_DIM)

    print(
        "Trainable parameters:",
        sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        ),
        flush=True,
    )

    # Obtain channel information from the actual shared encoder.
    encoder_channels = [
        layer.out_channels
        for layer in model.encoder.features
        if isinstance(layer, nn.Conv3d)
    ]

    print(
        "Encoder channels:",
        encoder_channels,
        flush=True,
    )

    class_weights = calculate_class_weights(
        train_data
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_val_macro_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0

    epochs_without_improvement = 0
    history = []

    checkpoint_path = (
        OUTPUT_DIR / "best_classifier.pth"
    )

    for epoch in range(EPOCHS):

        (
            train_loss,
            train_accuracy,
            train_macro_f1,
        ) = run_training_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )

        (
            val_loss,
            val_accuracy,
            val_balanced_accuracy,
            val_macro_f1,
            _,
            _,
        ) = evaluate(
            model,
            val_loader,
            criterion,
        )

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "train_macro_f1": train_macro_f1,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "val_balanced_accuracy": (
                    val_balanced_accuracy
                ),
                "val_macro_f1": val_macro_f1,
            }
        )

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Train Macro-F1: {train_macro_f1:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f} | "
            f"Val Balanced Acc: "
            f"{val_balanced_accuracy:.4f} | "
            f"Val Macro-F1: {val_macro_f1:.4f}",
            flush=True,
        )

        # Select best model using validation macro-F1.
        improved = (
            val_macro_f1 > best_val_macro_f1
            or (
                np.isclose(
                    val_macro_f1,
                    best_val_macro_f1,
                )
                and val_loss < best_val_loss
            )
        )

        if improved:

            best_val_macro_f1 = val_macro_f1
            best_val_loss = val_loss
            best_epoch = epoch + 1

            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "label_map": DIAGNOSIS_MAP,
                    "input_shape": INPUT_SHAPE,
                    "channels": encoder_channels,
                    "latent_dim": LATENT_DIM,
                    "num_classes": NUM_CLASSES,
                    "epoch": best_epoch,
                    "val_macro_f1": best_val_macro_f1,
                    "val_loss": best_val_loss,
                },
                checkpoint_path,
            )

            print(
                f"Saved best checkpoint at "
                f"epoch {best_epoch}.",
                flush=True,
            )

        else:

            epochs_without_improvement += 1

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):

            print(
                f"\nEarly stopping after "
                f"{epoch + 1} epochs. "
                f"Best epoch: {best_epoch}.",
                flush=True,
            )

            break

    # Save training history.
    history_path = (
        OUTPUT_DIR / "classifier_training_history.csv"
    )

    pd.DataFrame(history).to_csv(
        history_path,
        index=False,
    )

    if not checkpoint_path.is_file():
        raise RuntimeError(
            "Training ended without saving a checkpoint."
        )

    # -----------------------------------------------------------------
    # Final test evaluation
    # -----------------------------------------------------------------

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    (
        test_loss,
        test_accuracy,
        test_balanced_accuracy,
        test_macro_f1,
        all_labels,
        all_predictions,
    ) = evaluate(
        model,
        test_loader,
        criterion,
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=CLASS_NAMES,
        zero_division=0,
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(NUM_CLASSES)),
    )

    print(
        "\nBest checkpoint epoch:",
        checkpoint["epoch"],
    )

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    print(
        f"Test Balanced Accuracy: "
        f"{test_balanced_accuracy:.4f}"
    )

    print(
        f"Test Macro-F1: {test_macro_f1:.4f}"
    )

    print("\nClassification report:")
    print(report)

    print("Confusion matrix:")
    print(matrix)

    report_path = (
        OUTPUT_DIR / "classifier_test_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as report_file:

        report_file.write(
            f"Best checkpoint epoch: "
            f"{checkpoint['epoch']}\n"
        )

        report_file.write(
            f"Test loss: {test_loss:.4f}\n"
        )

        report_file.write(
            f"Test accuracy: {test_accuracy:.4f}\n"
        )

        report_file.write(
            f"Test balanced accuracy: "
            f"{test_balanced_accuracy:.4f}\n"
        )

        report_file.write(
            f"Test macro-F1: {test_macro_f1:.4f}\n\n"
        )

        report_file.write(
            "Classification report:\n"
        )

        report_file.write(report)

        report_file.write(
            "\nConfusion matrix:\n"
        )

        report_file.write(str(matrix))

    print("\nTraining complete.", flush=True)

    print("Checkpoint:", checkpoint_path)
    print("History:", history_path)
    print("Test report:", report_path)


if __name__ == "__main__":
    main()
