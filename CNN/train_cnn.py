import random
import pandas as pd
import numpy as np
import nibabel as nib
import torch

from pathlib import Path
from torch import nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    balanced_accuracy_score,
    accuracy_score
)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path.home() / "ucla_mri"
DATA_DIR = PROJECT_DIR / "data/ds000030"
PROCESSED_DIR = PROJECT_DIR / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_SHAPE = (96, 112, 96)
NUM_CLASSES = 4

BATCH_SIZE = 2
EPOCHS = 50
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001
EARLY_STOPPING_PATIENCE = 10

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Training on:", DEVICE, flush=True)

# --------------------------------------------------
# 2. LOAD PARTICIPANT INFORMATION
# --------------------------------------------------

participants = pd.read_csv(
    DATA_DIR / "participants.tsv",
    sep="\t"
)

participants["image_path"] = participants["participant_id"].apply(
    lambda p: PROCESSED_DIR / p / "t1.nii.gz"
)

participants = participants[
    participants["image_path"].apply(lambda p: p.is_file())
].dropna(subset=["diagnosis"]).copy()

participants["diagnosis"] = (
    participants["diagnosis"]
    .astype(str)
    .str.strip()
    .str.upper()
)

DIAGNOSIS_MAP = {
    "CONTROL": 0,
    "SCHZ": 1,
    "BIPOLAR": 2,
    "ADHD": 3
}

participants = participants[
    participants["diagnosis"].isin(DIAGNOSIS_MAP)
].copy()

participants["label"] = participants["diagnosis"].map(
    DIAGNOSIS_MAP
)

if set(participants["label"].unique()) != set(range(NUM_CLASSES)):
    raise ValueError("Not all four diagnostic classes are present.")

print("\nAvailable diagnoses:")
print(participants["diagnosis"].value_counts())
print("Usable MRI scans:", len(participants))

# --------------------------------------------------
# 3. MRI DATASET AND NORMALIZATION
# --------------------------------------------------

class MRIDataset(Dataset):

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
            neginf=0.0
        )

        if image.shape != INPUT_SHAPE:
            raise ValueError(
                f"Unexpected MRI shape: {image.shape}"
            )

        # Normalize non-background voxels within each scan.
        mask = np.abs(image) > 1e-6

        if mask.sum() == 0:
            raise ValueError(
                f"Empty MRI volume: {row['image_path']}"
            )

        values = image[mask]
        mean = values.mean()
        std = values.std()

        if std < 1e-6:
            raise ValueError(
                f"Constant MRI volume: {row['image_path']}"
            )

        normalized = np.zeros_like(image)

        normalized[mask] = np.clip(
            (values - mean) / std,
            -5.0,
            5.0
        )

        image_tensor = torch.from_numpy(
            normalized
        ).unsqueeze(0)

        label = torch.tensor(
            int(row["label"]),
            dtype=torch.long
        )

        return image_tensor, label

# --------------------------------------------------
# 4. TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

train_data, temp_data = train_test_split(
    participants,
    test_size=0.30,
    random_state=SEED,
    stratify=participants["label"]
)

val_data, test_data = train_test_split(
    temp_data,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_data["label"]
)

print("\nDataset sizes:")
print("Train:", len(train_data))
print("Validation:", len(val_data))
print("Test:", len(test_data))

# Calculate class weights using training data only.

class_counts = np.bincount(
    train_data["label"].values,
    minlength=NUM_CLASSES
)

class_weights = len(train_data) / (
    NUM_CLASSES * class_counts
)

print("\nTraining class counts:", class_counts)
print("Class weights:", class_weights)

train_loader = DataLoader(
    MRIDataset(train_data),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    MRIDataset(val_data),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

test_loader = DataLoader(
    MRIDataset(test_data),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=torch.cuda.is_available()
)

# --------------------------------------------------
# 5. CNN ARCHITECTURE
# --------------------------------------------------

class CNN3D(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv3d(1, 16, 3, stride=2, padding=1),
            nn.GroupNorm(8, 16),
            nn.SiLU(),

            nn.Conv3d(16, 32, 3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),

            nn.Conv3d(32, 48, 3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),

            nn.Conv3d(48, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),

            nn.AdaptiveAvgPool3d(1),
            nn.Flatten()
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(64, NUM_CLASSES)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


model = CNN3D().to(DEVICE)

# Weighted loss helps prevent the model from favoring CONTROL.

weights_tensor = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)

criterion = nn.CrossEntropyLoss(
    weight=weights_tensor
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3
)

print("\nCNN initialized.", flush=True)

# --------------------------------------------------
# 6. TRAINING AND VALIDATION
# --------------------------------------------------

best_val_loss = float("inf")
epochs_without_improvement = 0

CHECKPOINT_PATH = OUTPUT_DIR / "best_cnn_weighted.pth"

for epoch in range(EPOCHS):

    # TRAINING

    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(images)
        loss = criterion(predictions, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * labels.size(0)

        train_correct += (
            predictions.argmax(1) == labels
        ).sum().item()

        train_total += labels.size(0)

    train_loss /= train_total
    train_accuracy = train_correct / train_total

    # VALIDATION

    model.eval()

    val_loss = 0.0
    val_predictions = []
    val_labels = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            predictions = model(images)
            loss = criterion(predictions, labels)

            val_loss += loss.item() * labels.size(0)

            val_predictions.extend(
                predictions.argmax(1).cpu().numpy()
            )

            val_labels.extend(
                labels.cpu().numpy()
            )

    val_loss /= len(val_labels)

    val_accuracy = accuracy_score(
        val_labels, val_predictions
    )

    val_f1 = f1_score(
        val_labels,
        val_predictions,
        labels=list(range(NUM_CLASSES)),
        average="macro",
        zero_division=0
    )

    val_balanced_accuracy = balanced_accuracy_score(
        val_labels,
        val_predictions
    )

    scheduler.step(val_loss)

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch {epoch+1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_accuracy:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_accuracy:.4f} | "
        f"Val Macro F1: {val_f1:.4f} | "
        f"Val Balanced Acc: {val_balanced_accuracy:.4f} | "
        f"LR: {current_lr:.6f}",
        flush=True
    )

    # SAVE BEST CHECKPOINT BASED ON VALIDATION LOSS

    if val_loss < best_val_loss:

        best_val_loss = val_loss
        epochs_without_improvement = 0

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "label_map": DIAGNOSIS_MAP,
                "epoch": epoch + 1,
                "best_val_loss": best_val_loss,
                "input_shape": INPUT_SHAPE
            },
            CHECKPOINT_PATH
        )

        print("Best model saved.", flush=True)

    else:
        epochs_without_improvement += 1

    # EARLY STOPPING

    if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

        print(
            f"Early stopping at epoch {epoch+1}.",
            flush=True
        )
        break

# --------------------------------------------------
# 7. LOAD BEST MODEL
# --------------------------------------------------

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print(
    "\nBest checkpoint epoch:",
    checkpoint["epoch"]
)

# --------------------------------------------------
# 8. FINAL TEST EVALUATION
# --------------------------------------------------

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        predictions = model(images)

        all_predictions.extend(
            predictions.argmax(1).cpu().numpy()
        )

        all_labels.extend(labels.numpy())

class_names = [
    name for name, number in sorted(
        DIAGNOSIS_MAP.items(),
        key=lambda x: x[1]
    )
]

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=class_names,
    zero_division=0
)

matrix = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES))
)

test_accuracy = accuracy_score(
    all_labels, all_predictions
)

test_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

test_balanced_accuracy = balanced_accuracy_score(
    all_labels, all_predictions
)

print("\nFINAL TEST RESULTS")
print("Accuracy:", round(test_accuracy, 4))
print("Macro F1:", round(test_f1, 4))
print("Balanced Accuracy:", round(test_balanced_accuracy, 4))
print("\nClassification Report:")
print(report)
print("\nConfusion Matrix:")
print(matrix)

# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

REPORT_PATH = OUTPUT_DIR / "classification_report_weighted.txt"

with open(REPORT_PATH, "w") as f:

    f.write("Best checkpoint epoch: ")
    f.write(str(checkpoint["epoch"]) + "\n\n")

    f.write(f"Accuracy: {test_accuracy:.4f}\n")
    f.write(f"Macro F1: {test_f1:.4f}\n")
    f.write(
        f"Balanced Accuracy: {test_balanced_accuracy:.4f}\n\n"
    )

    f.write(report)
    f.write("\nConfusion Matrix:\n")
    f.write(str(matrix))

print("\nTraining complete.", flush=True)
print("Checkpoint:", CHECKPOINT_PATH, flush=True)
print("Report:", REPORT_PATH, flush=True)
