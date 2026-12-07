"""UCLA ResNet-50V2 on T1 axial slices (BIPOLAR vs SCHZ) -- HPC version.

Usage:
    python ucla_resnet50v2_hpc.py --data_dir /path/to/ucla-la5c-t1 \
        --tsv /path/to/participants.tsv --out_dir results [--run_test]
"""
import os

os.environ['KERAS_BACKEND'] = 'torch'  # must be set before importing keras

import argparse
import random
from pathlib import Path

import keras
import keras_tuner as kt
import matplotlib
matplotlib.use('Agg')  # no display on HPC nodes
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import rotate
from sklearn.metrics import (ConfusionMatrixDisplay, balanced_accuracy_score,
                             classification_report, confusion_matrix, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm.auto import tqdm

parser = argparse.ArgumentParser()
parser.add_argument('--data_dir', required=True, help='folder containing sub-*/anat/*_T1w.nii.gz')
parser.add_argument('--tsv', required=True, help='participants.tsv (needs participant_id and diagnosis)')
parser.add_argument('--out_dir', default='results')
parser.add_argument('--run_test', action='store_true', help='final held-out test evaluation')
args = parser.parse_args()

DATA_DIR = Path(args.data_dir)
TSV = Path(args.tsv)
OUT = Path(args.out_dir)
OUT.mkdir(parents=True, exist_ok=True)

GROUPS = ['BIPOLAR', 'SCHZ']   # [negative, positive]
N_SLICES = 20                  # slices per participant
IMG_SIZE = 224
FROZEN_LAYERS = 75
FREEZE_BN = True               # keep pretrained BatchNorm statistics
L2 = 1e-4
DROPOUT = 0.2
LR = 5e-5
BATCH = 16
EPOCHS = 5
WEIGHTS = 'imagenet'
K = 5

keras.utils.set_random_seed(42)

# ------------------------------------------------------------------ participants and split
subjects = pd.read_csv(TSV, sep='\t').set_index('participant_id')
all_paths = sorted(DATA_DIR.glob('sub-*/anat/*_T1w.nii.gz'))
if not all_paths:
    all_paths = sorted(DATA_DIR.glob('sub-*/**/*.nii.gz'))
assert all_paths, f'No subject NIfTI files found in {DATA_DIR}'

paths = [p for p in all_paths
         if p.parent.parent.name in subjects.index and subjects.at[p.parent.parent.name, 'diagnosis'] in GROUPS]
y = np.array([GROUPS.index(subjects.at[p.parent.parent.name, 'diagnosis']) for p in paths])
print(dict(zip(GROUPS, np.bincount(y, minlength=2))))

train, rest = train_test_split(np.arange(len(paths)), test_size=.30, stratify=y, random_state=42)
val, test = train_test_split(rest, test_size=.50, stratify=y[rest], random_state=42)
print(f'participants: train {len(train)}, validation {len(val)}, test {len(test)}')

cv_indices = np.concatenate([train, val])
cv_y = y[cv_indices]
skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=42)


# ------------------------------------------------------------------ slices
def load_slices(path):
    try:
        v = nib.as_closest_canonical(nib.load(path)).get_fdata(dtype=np.float32)
    except (EOFError, OSError) as e:
        raise RuntimeError(f'Damaged or incomplete file: {path}') from e
    brain = v != 0  # assumes the background is exactly 0
    lo, hi = np.percentile(v[brain], [1, 99])
    v = np.where(brain, np.clip((v - lo) / (hi - lo + 1e-8), 0, 1), 0).astype(np.float32)

    z = np.where(brain.any(axis=(0, 1)))[0]  # axial positions containing brain
    span = z[-1] - z[0]
    picks = np.linspace(z[0] + 0.30 * span, z[0] + 0.70 * span, N_SLICES).round().astype(int)

    out = []
    for k in picks:
        s = np.rot90(v[:, :, k])
        side = max(s.shape)  # pad to a square so the brain is not stretched
        square = np.zeros((side, side), np.float32)
        top, left = (side - s.shape[0]) // 2, (side - s.shape[1]) // 2
        square[top:top + s.shape[0], left:left + s.shape[1]] = s
        out.append(np.asarray(Image.fromarray(square).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)))
    return np.stack(out)


# stored as 8-bit to save memory
cache = np.stack([(load_slices(p) * 255).round().astype(np.uint8) for p in tqdm(paths)])


class AugmentedSlices(keras.utils.PyDataset):
    def __init__(self, people, shuffle=False, augment=False):
        super().__init__()
        self.items = [(i, k) for i in people for k in range(N_SLICES)]
        self.shuffle = shuffle
        self.augment = augment
        self.rng = np.random.default_rng(42)
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.items) / BATCH))

    def __getitem__(self, b):
        chosen = self.items[b * BATCH:(b + 1) * BATCH]

        x_batch = []
        for i, k in chosen:
            slice_img = cache[i, k].copy()

            # Apply online data augmentation for training sets
            if self.augment:
                # Random horizontal flip
                if random.random() > 0.5:
                    slice_img = np.fliplr(slice_img)
                # Random rotation (-10 to +10 degrees)
                if random.random() > 0.5:
                    angle = random.uniform(-10, 10)
                    slice_img = rotate(slice_img, angle, reshape=False, order=1, mode='constant', cval=0)

            x_batch.append(slice_img)

        x = np.stack(x_batch).astype(np.float32) / 127.5 - 1
        x = np.repeat(x[..., None], 3, axis=-1)
        t = np.array([y[i] for i, _ in chosen], np.float32)[:, None]
        return x, t

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.items)


# ------------------------------------------------------------------ model
shape = (IMG_SIZE, IMG_SIZE, 3)


def build_model(frozen, l2, dropout, lr):
    base = keras.applications.ResNet50V2(include_top=False, weights=WEIGHTS, input_shape=shape)
    for layer in base.layers[:frozen]:
        layer.trainable = False

    inputs = keras.Input(shape)
    h = base(inputs, training=False) if FREEZE_BN else base(inputs)
    h = keras.layers.GlobalAveragePooling2D()(h)
    h = keras.layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(l2))(h)
    h = keras.layers.Dropout(dropout)(h)
    outputs = keras.layers.Dense(1, activation='sigmoid')(h)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(lr), loss='binary_crossentropy', metrics=['accuracy'])
    return model


def class_weights(people):
    counts = np.bincount(y[people])
    return {c: len(people) / (2 * n) for c, n in enumerate(counts)}


def participant_probs(model, people):
    return model.predict(AugmentedSlices(people), verbose=0).reshape(len(people), N_SLICES).mean(axis=1)


# ------------------------------------------------------------------ reporting
def report(name, actual, prob):
    predicted = (prob >= 0.5).astype(int)
    bacc, auc = balanced_accuracy_score(actual, predicted), roc_auc_score(actual, prob)
    text = (f'{name}: balanced accuracy {bacc:.1%}, AUC {auc:.3f}, {len(actual)} participants '
            f'(chance: 50%, AUC 0.5)\n'
            f'{classification_report(actual, predicted, labels=[0, 1], target_names=GROUPS, zero_division=0)}\n'
            f'confusion matrix (rows = actual, cols = predicted, order {GROUPS}):\n'
            f'{confusion_matrix(actual, predicted, labels=[0, 1])}\n')
    print(text)
    with open(OUT / 'reports.txt', 'a') as f:
        f.write(text + '\n' + '=' * 70 + '\n')
    ConfusionMatrixDisplay.from_predictions(actual, predicted, labels=[0, 1], display_labels=GROUPS,
                                            cmap='Blues', colorbar=False)
    plt.title(name)
    plt.savefig(OUT / f'confusion_{name}.png', dpi=150, bbox_inches='tight')
    plt.close()


def run_cv(name, cfg):
    print(f'\n##### 5-fold CV: {name} {cfg}')
    oof = np.zeros(len(cv_indices))
    accs, aucs = [], []
    for fold, (train_idx, val_idx) in enumerate(skf.split(cv_indices, cv_y)):
        print(f'=== Fold {fold + 1}/{K} ===')
        fold_train, fold_val = cv_indices[train_idx], cv_indices[val_idx]
        model = build_model(cfg['frozen'], cfg['l2'], cfg['dropout'], cfg['lr'])
        model.fit(
            AugmentedSlices(fold_train, shuffle=True, augment=cfg['augment']),
            validation_data=AugmentedSlices(fold_val, augment=False),
            epochs=cfg['epochs'],
            class_weight=class_weights(fold_train),
            verbose=2)
        p_val = participant_probs(model, fold_val)
        oof[val_idx] = p_val
        acc = balanced_accuracy_score(y[fold_val], (p_val >= 0.5).astype(int))
        auc = roc_auc_score(y[fold_val], p_val)
        accs.append(acc); aucs.append(auc)
        print(f'Fold {fold + 1} Results -> Balanced Acc: {acc:.1%}, AUC: {auc:.3f}')
        keras.backend.clear_session()
    print(f'Mean Balanced Accuracy: {np.mean(accs):.1%} +/- {np.std(accs):.1%}')
    print(f'Mean AUC: {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}')
    report(f'cv_{name}', cv_y, oof)


# ------------------------------------------------------------------ Bayesian optimization (KerasTuner)
def build_tunable_model(hp):
    frozen_layers_tuned = hp.Int('frozen_layers', min_value=50, max_value=150, step=25)
    l2_tuned = hp.Float('l2_strength', min_value=1e-5, max_value=1e-2, sampling='log')
    dropout_tuned = hp.Float('dropout_rate', min_value=0.1, max_value=0.6, step=0.1)
    lr_tuned = hp.Float('learning_rate', min_value=1e-5, max_value=5e-4, sampling='log')
    return build_model(frozen_layers_tuned, l2_tuned, dropout_tuned, lr_tuned)


tuner = kt.BayesianOptimization(
    build_tunable_model,
    objective='val_accuracy',
    max_trials=5,
    executions_per_trial=1,
    directory=str(OUT / 'tuner_results'),
    project_name='resnet_tuning',
    overwrite=True
)
tuner.search(
    AugmentedSlices(train, shuffle=True), validation_data=AugmentedSlices(val),
    epochs=3, class_weight=class_weights(train))

best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]
tuned = dict(frozen=int(best_hps.get('frozen_layers')), l2=float(best_hps.get('l2_strength')),
             dropout=float(best_hps.get('dropout_rate')), lr=float(best_hps.get('learning_rate')),
             epochs=6, augment=True)
print(f"""
Hyperparameter Search Complete!
Best Frozen Layers Count: {tuned['frozen']}
Best L2 Regularization: {tuned['l2']:.6f}
Best Dropout Rate: {tuned['dropout']:.2f}
Best Learning Rate: {tuned['lr']:.6f}
""")

# ------------------------------------------------------------------ frozen-layer / dropout / L2 / LR experiments
configs = {
    'baseline_frozen75': dict(frozen=FROZEN_LAYERS, l2=L2, dropout=DROPOUT, lr=LR, epochs=EPOCHS, augment=False),
    'regularized_frozen75': dict(frozen=75, l2=1e-3, dropout=0.4, lr=3e-5, epochs=5, augment=False),
    'full_freeze_aug': dict(frozen=190, l2=2e-3, dropout=0.5, lr=5e-5, epochs=6, augment=True),
    'tuned_aug': tuned,
}
for name, cfg in configs.items():
    run_cv(name, cfg)

# ------------------------------------------------------------------ SVM baseline on frozen ResNet50V2 embeddings
base_extractor = keras.applications.ResNet50V2(include_top=False, weights=WEIGHTS, input_shape=shape)
inputs = keras.Input(shape)
pool_out = keras.layers.GlobalAveragePooling2D()(base_extractor(inputs, training=False))
feature_extractor = keras.Model(inputs, pool_out)


def embed(people):
    feats = []
    for i in tqdm(people):
        s = np.repeat((cache[i].astype(np.float32) / 127.5 - 1.0)[..., None], 3, axis=-1)
        feats.append(feature_extractor.predict(s, verbose=0).mean(axis=0))  # average the 20 slice vectors
    return np.stack(feats)


def make_svm():
    return Pipeline([('scaler', StandardScaler()),
                     ('svm', SVC(kernel='linear', C=0.1, probability=True, random_state=42))])


X_cv = embed(cv_indices)
print(f'Extracted feature matrix shape: {X_cv.shape}')
svm_oof = np.zeros(len(cv_indices))
svm_accs, svm_aucs = [], []
for fold, (train_idx, val_idx) in enumerate(skf.split(X_cv, cv_y)):
    clf = make_svm().fit(X_cv[train_idx], cv_y[train_idx])
    probs = clf.predict_proba(X_cv[val_idx])[:, 1]
    svm_oof[val_idx] = probs
    acc = balanced_accuracy_score(cv_y[val_idx], clf.predict(X_cv[val_idx]))
    auc = roc_auc_score(cv_y[val_idx], probs)
    svm_accs.append(acc); svm_aucs.append(auc)
    print(f'Fold {fold + 1} -> SVM Balanced Acc: {acc:.1%}, AUC: {auc:.3f}')
print(f'Mean Balanced Accuracy: {np.mean(svm_accs):.1%} +/- {np.std(svm_accs):.1%}')
print(f'Mean AUC: {np.mean(svm_aucs):.3f} +/- {np.std(svm_aucs):.3f}')
report('cv_svm_embeddings', cv_y, svm_oof)

# ------------------------------------------------------------------ final held-out test (train+val only used for fitting)
if args.run_test:
    final = build_model(tuned['frozen'], tuned['l2'], tuned['dropout'], tuned['lr'])
    final.fit(AugmentedSlices(cv_indices, shuffle=True, augment=True),
              epochs=tuned['epochs'], class_weight=class_weights(cv_indices), verbose=2)
    report('test_tuned_resnet', y[test], participant_probs(final, test))

    svm = make_svm().fit(X_cv, cv_y)
    report('test_svm_embeddings', y[test], svm.predict_proba(embed(test))[:, 1])
