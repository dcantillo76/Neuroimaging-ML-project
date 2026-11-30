"""Pretrain the T1 convolutional autoencoder on one GPU or smoke-test on CPU."""

import argparse
import fcntl
import math
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import nibabel as nib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, RandomSampler

from autoencoder import ConvAutoencoder


class T1Volumes(Dataset):
    def __init__(self, root, scans, shape):
        self.root = root
        self.scans = scans
        self.shape = shape

    def __len__(self):
        return len(self.scans)

    def __getitem__(self, index):
        path = self.root / self.scans[index] / "t1.nii.gz"
        image = nib.load(path)
        if image.shape != self.shape:
            raise ValueError(f"{path}: expected {self.shape}, got {image.shape}")
        volume = image.get_fdata(dtype=np.float32)
        return torch.from_numpy(np.ascontiguousarray(volume)).unsqueeze(0)


def split_scans(scans, fraction, seed):
    subjects = sorted({name.split("_")[0] for name in scans})
    if len(subjects) < 2:
        raise ValueError("Training and validation require at least two participants")
    random.Random(seed).shuffle(subjects)
    count = max(1, min(len(subjects) - 1, round(len(subjects) * fraction)))
    held_out = set(subjects[:count])
    return {
        "train": [s for s in scans if s.split("_")[0] not in held_out],
        "validation": [s for s in scans if s.split("_")[0] in held_out],
    }


def atomic_save(value, path):
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
    try:
        torch.save(value, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def run_epoch(model, loader, device, use_bf16, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = torch.zeros((), device=device, dtype=torch.float64)
    with torch.set_grad_enabled(training):
        for volumes in loader:
            volumes = volumes.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                reconstruction = model(volumes)
            loss = nn.functional.mse_loss(reconstruction.float(), volumes)
            if not loss.isfinite().item():
                raise FloatingPointError("Non-finite reconstruction loss")
            if training:
                loss.backward()
                optimizer.step()
            total += loss.detach().double() * len(volumes)
    return total.item() / len(loader.dataset)


def train(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable: run inside a GPU allocation with CUDA-enabled PyTorch")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    model = ConvAutoencoder().to(device)
    shape = model.encoder.input_shape
    scans = sorted(p.parent.name for p in args.data.glob("sub-*/t1.nii.gz"))
    split = split_scans(scans, args.val_fraction, args.seed)
    settings = dict(seed=args.seed, batch_size=args.batch_size, lr=args.lr,
                    val_fraction=args.val_fraction, shape=shape, latent_dim=model.encoder.latent_dim)
    last = args.output / "last.pt"
    best = args.output / "best_encoder.pt"
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    start, best_loss, best_weights = 1, math.inf, None
    if args.resume:
        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        if checkpoint["split"] != split or checkpoint["settings"] != settings:
            raise ValueError("Checkpoint data split or training settings differ from this run")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start = checkpoint["epoch"] + 1
        best_loss, best_weights = checkpoint["best_val_mse"], checkpoint["best_encoder"]
        atomic_save(best_weights, best)  # Recover even if interrupted during export.
        del checkpoint
    elif last.exists() or best.exists():
        raise FileExistsError(f"Existing run in {args.output}: pass --resume or use another directory")

    generator = torch.Generator()
    common = dict(batch_size=args.batch_size, num_workers=args.workers,
                  persistent_workers=args.workers > 0, pin_memory=device.type == "cuda")
    training = T1Volumes(args.data, split["train"], shape)
    sampler = RandomSampler(training, generator=generator)
    train_loader = DataLoader(training, sampler=sampler, **common)
    val_loader = DataLoader(T1Volumes(args.data, split["validation"], shape), **common)
    print(f"Device: {torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU'}; "
          f"precision: {'bfloat16 mixed' if use_bf16 else 'float32'}; "
          f"volumes: {len(train_loader.dataset)} train, {len(val_loader.dataset)} validation",
          flush=True)
    for epoch in range(start, args.epochs + 1):
        generator.manual_seed(args.seed + epoch)
        training_loss = run_epoch(model, train_loader, device, use_bf16, optimizer)
        validation_loss = run_epoch(model, val_loader, device, use_bf16)
        improved = validation_loss < best_loss
        if improved:
            best_loss = validation_loss
            best_weights = {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()}
        atomic_save(dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         settings=settings, split=split, best_val_mse=best_loss,
                         best_encoder=best_weights), last)
        if improved:
            atomic_save(best_weights, best)
        print(f"Epoch {epoch}/{args.epochs}  train MSE {training_loss:.6f}  "
              f"validation MSE {validation_loss:.6f}  best {best_loss:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="preprocessed cohort directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100, help="total target epochs including resumed epochs")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0:
        parser.error("epochs and batch size must be positive; workers must be nonnegative")
    if not (0 < args.val_fraction < 1 and math.isfinite(args.lr) and args.lr > 0):
        parser.error("validation fraction must be between 0 and 1 and learning rate must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".train.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another training process is using {args.output}")
        train(args)


if __name__ == "__main__":
    main()
