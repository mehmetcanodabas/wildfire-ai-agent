from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from decoder import WildfireDecoder


ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT_DIR / "data" / "processed" / "training_dataset.csv"
)

EMBEDDINGS_DIR = ROOT_DIR / "data" / "embeddings"

MODELS_DIR = ROOT_DIR / "models"

RESULTS_DIR = ROOT_DIR / "results" / "decoder_training"

BEST_MODEL_PATH = MODELS_DIR / "wildfire_decoder.pt"

CHECKPOINT_PATH = MODELS_DIR / "wildfire_decoder_checkpoint.pt"

HISTORY_PATH = RESULTS_DIR / "training_history.csv"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
EPOCHS = 30
BATCH_SIZE = 2
LEARNING_RATE = 0.001
THRESHOLD = 0.50
NUM_THREADS = 2

DEVICE = torch.device("cpu")

RESUME_TRAINING = True

torch.set_num_threads(NUM_THREADS)
torch.set_num_interop_threads(1)

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)


class WildfireEmbeddingDataset(Dataset):

    def __init__(self, manifest, split):

        self.dataset = (
            manifest.loc[manifest["split"] == split]
            .sort_values("sample_id")
            .reset_index(drop=True)
        )

        self.split = split

    def __len__(self):

        return len(self.dataset)

    def __getitem__(self, index):

        row = self.dataset.iloc[index]

        embedding_path = (
            EMBEDDINGS_DIR
            / self.split
            / f"{row['sample_id']}.pt"
        )

        sample = torch.load(
            embedding_path,
            map_location="cpu",
            weights_only=True
        )

        assert sample["sample_id"] == row["sample_id"]
        assert sample["split"] == self.split

        features = (
            sample["features"]
            .float()
            .contiguous()
        )

        mask = (
            sample["mask"]
            .float()
            .unsqueeze(0)
            .contiguous()
        )

        assert features.shape == (1536, 32, 32)
        assert mask.shape == (1, 512, 512)

        return features, mask


def calculate_metrics(tp, fp, fn, tn):

    eps = 1e-8

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    fpr = fp / (fp + tn + eps)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn
    }


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer
):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for features, masks in loader:

        features = features.to(DEVICE)
        masks = masks.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        logits = model(features)

        assert logits.shape == masks.shape

        loss = criterion(logits, masks)

        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")

        loss.backward()

        optimizer.step()

        batch_size = features.size(0)

        total_loss += loss.item() * batch_size

        total_samples += batch_size

    return total_loss / total_samples


def validate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    tp = fp = fn = tn = 0

    with torch.inference_mode():

        for features, masks in loader:

            features = features.to(DEVICE)
            masks = masks.to(DEVICE)

            logits = model(features)

            assert logits.shape == masks.shape

            loss = criterion(logits, masks)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite validation loss.")

            probabilities = torch.sigmoid(logits)

            predictions = probabilities >= THRESHOLD

            targets = masks >= 0.5

            tp += int((predictions & targets).sum().item())

            fp += int((predictions & ~targets).sum().item())

            fn += int((~predictions & targets).sum().item())

            tn += int((~predictions & ~targets).sum().item())

            batch_size = features.size(0)

            total_loss += loss.item() * batch_size

            total_samples += batch_size

    metrics = calculate_metrics(tp, fp, fn, tn)

    metrics["loss"] = total_loss / total_samples

    return metrics


def atomic_torch_save(payload, path):

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(payload, temporary_path)

    temporary_path.replace(path)


def save_history(history):

    history_df = pd.DataFrame(history)

    temporary_path = HISTORY_PATH.with_suffix(".csv.tmp")

    history_df.to_csv(
        temporary_path,
        index=False
    )

    temporary_path.replace(HISTORY_PATH)


def save_training_curves(history, best_epoch):

    history_df = pd.DataFrame(history)

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 10)
    )

    epochs = history_df["epoch"]

    axes[0, 0].plot(
        epochs,
        history_df["train_loss"],
        label="Training Loss"
    )

    axes[0, 0].plot(
        epochs,
        history_df["val_loss"],
        label="Validation Loss"
    )

    axes[0, 0].set_title("Training and Validation Loss")
    axes[0, 0].legend()

    axes[0, 1].plot(
        epochs,
        history_df["val_f1"],
        label="Validation F1"
    )

    axes[0, 1].plot(
        epochs,
        history_df["val_iou"],
        label="Validation IoU"
    )

    axes[0, 1].set_title("Validation Segmentation Metrics")
    axes[0, 1].set_ylim(0, 1.05)
    axes[0, 1].legend()

    axes[1, 0].plot(
        epochs,
        history_df["val_precision"],
        label="Precision"
    )

    axes[1, 0].plot(
        epochs,
        history_df["val_recall"],
        label="Recall"
    )

    axes[1, 0].set_title("Validation Precision and Recall")
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].legend()

    axes[1, 1].plot(
        epochs,
        history_df["val_fpr"],
        label="False Positive Rate"
    )

    axes[1, 1].set_title("Validation False Positive Rate")
    axes[1, 1].legend()

    for ax in axes.ravel():

        ax.axvline(
            best_epoch,
            color="gray",
            linestyle="--",
            alpha=0.7
        )

        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)

    fig.suptitle(
        "Wildfire Decoder Training\n"
        f"Best validation epoch: {best_epoch}",
        fontsize=15
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    fig.savefig(
        RESULTS_DIR / "training_curves.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    start_time = time.time()

    manifest = pd.read_csv(DATASET_PATH)

    assert manifest["sample_id"].is_unique
    assert len(manifest) == 153

    assert manifest["split"].eq("train").sum() == 142
    assert manifest["split"].eq("validation").sum() == 6
    assert manifest["split"].eq("test").sum() == 5

    assert manifest.groupby("uuid")["split"].nunique().max() == 1

    assert (
        manifest.groupby("spatial_group")["split"]
        .nunique().max() == 1
    )

    train_dataset = WildfireEmbeddingDataset(
        manifest, "train"
    )

    validation_dataset = WildfireEmbeddingDataset(
        manifest, "validation"
    )

    split_signature = (
        manifest[["sample_id", "split"]]
        .sort_values("sample_id")
        .values.tolist()
    )

    training_config = {
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "threshold": THRESHOLD,
        "random_state": RANDOM_STATE,
        "loss": "BCEWithLogitsLoss",
        "model": "WildfireDecoder"
    }

    loader_generator = torch.Generator()

    loader_generator.manual_seed(RANDOM_STATE)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        generator=loader_generator
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    model = WildfireDecoder().to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Device:", DEVICE)
    print("CPU threads:", torch.get_num_threads())
    print("PyTorch version:", torch.__version__)
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(validation_dataset))
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(validation_loader))
    print("Trainable parameters:", f"{parameter_count:,}")
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Loss: BCEWithLogitsLoss")
    print("Threshold:", THRESHOLD)
    print("Epochs:", EPOCHS)

    print(
        "Mean training burned ratio:",
        f"{train_dataset.dataset['burned_ratio'].mean() * 100:.2f}%"
    )

    start_epoch = 1
    best_epoch = 0
    best_iou = -1.0

    best_model_state = None

    history = []

    # Restore the training state when a compatible checkpoint exists.
    if RESUME_TRAINING and CHECKPOINT_PATH.exists():

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        if checkpoint["split_signature"] != split_signature:

            raise RuntimeError(
                "Dataset split differs from checkpoint."
            )

        if checkpoint["training_config"] != training_config:

            raise RuntimeError(
                "Training configuration differs from checkpoint."
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1

        best_epoch = checkpoint["best_epoch"]
        best_iou = checkpoint["best_iou"]

        best_model_state = checkpoint["best_model_state"]

        history = checkpoint["history"]

        torch.set_rng_state(
            checkpoint["torch_rng_state"]
        )

        loader_generator.set_state(
            checkpoint["loader_rng_state"]
        )

        atomic_torch_save(
            best_model_state,
            BEST_MODEL_PATH
        )

        save_history(history)

        if start_epoch > EPOCHS:

            print("\nTraining already completed.")
            print("Restoring saved results.")

        else:

            print("\nResuming training from epoch:", start_epoch)

        print("Best saved epoch:", best_epoch)
        print("Best saved IoU:", f"{best_iou:.4f}")

    else:

        # Avoid overwriting a trained model without a resume checkpoint.
        if RESUME_TRAINING and BEST_MODEL_PATH.exists():

            raise RuntimeError(
                "A trained model already exists, "
                "but its training checkpoint is missing. "
                "Restore the checkpoint or explicitly disable resuming."
            )

        print("\nStarting decoder training from scratch.")

    if start_epoch <= EPOCHS:
        print("\nTraining started...\n")

    for epoch in range(start_epoch, EPOCHS + 1):

        epoch_start = time.time()

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer
        )

        val_metrics = validate(
            model=model,
            loader=validation_loader,
            criterion=criterion
        )

        elapsed = time.time() - epoch_start

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_iou": val_metrics["iou"],
            "val_fpr": val_metrics["fpr"],
            "epoch_time_seconds": elapsed
        }

        history.append(record)

        improved = val_metrics["iou"] > best_iou

        if improved:

            best_iou = val_metrics["iou"]

            best_epoch = epoch

            best_model_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }

        # Save the complete resumable state after each epoch.
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_epoch": best_epoch,
            "best_iou": best_iou,
            "best_model_state": best_model_state,
            "history": history,
            "torch_rng_state": torch.get_rng_state(),
            "loader_rng_state": loader_generator.get_state(),
            "split_signature": split_signature,
            "training_config": training_config
        }

        atomic_torch_save(
            checkpoint,
            CHECKPOINT_PATH
        )

        if improved:

            atomic_torch_save(
                best_model_state,
                BEST_MODEL_PATH
            )

        save_history(history)

        message = (
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss={train_loss:.4f} | "
            f"Val Loss={val_metrics['loss']:.4f} | "
            f"P={val_metrics['precision']:.4f} | "
            f"R={val_metrics['recall']:.4f} | "
            f"F1={val_metrics['f1']:.4f} | "
            f"IoU={val_metrics['iou']:.4f} | "
            f"FPR={val_metrics['fpr']:.4f} | "
            f"Time={elapsed:.2f}s"
        )

        if improved:
            message += " | BEST MODEL SAVED"

        print(message, flush=True)

    if not history:
        raise RuntimeError("No training history available.")

    # Evaluate the checkpoint selected by validation IoU.
    model.load_state_dict(
        torch.load(
            BEST_MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    )

    best_metrics = validate(
        model=model,
        loader=validation_loader,
        criterion=criterion
    )

    save_training_curves(history, best_epoch)

    total_elapsed = sum(
        record["epoch_time_seconds"]
        for record in history
    )

    summary = pd.DataFrame([
        {
            "training_samples": len(train_dataset),
            "validation_samples": len(validation_dataset),
            "trainable_parameters": parameter_count,
            "completed_epochs": len(history),
            "best_epoch": best_epoch,
            "best_val_loss": best_metrics["loss"],
            "best_val_precision": best_metrics["precision"],
            "best_val_recall": best_metrics["recall"],
            "best_val_f1": best_metrics["f1"],
            "best_val_iou": best_metrics["iou"],
            "best_val_fpr": best_metrics["fpr"],
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "threshold": THRESHOLD,
            "training_time_seconds": total_elapsed
        }
    ])

    summary.to_csv(
        RESULTS_DIR / "training_summary.csv",
        index=False
    )

    print("\nTraining Summary")

    print("Completed epochs:", len(history))
    print("Best epoch:", best_epoch)

    print(
        "Best validation loss:",
        f"{best_metrics['loss']:.4f}"
    )

    print(
        "Best validation precision:",
        f"{best_metrics['precision']:.4f}"
    )

    print(
        "Best validation recall:",
        f"{best_metrics['recall']:.4f}"
    )

    print(
        "Best validation F1:",
        f"{best_metrics['f1']:.4f}"
    )

    print(
        "Best validation IoU:",
        f"{best_metrics['iou']:.4f}"
    )

    print(
        "Best validation FPR:",
        f"{best_metrics['fpr']:.4f}"
    )

    print("Total epoch time:", f"{total_elapsed:.2f} seconds")

    print(
        "Current run time:",
        f"{time.time() - start_time:.2f} seconds"
    )

    print("\nBest model:", BEST_MODEL_PATH)
    print("Training checkpoint:", CHECKPOINT_PATH)
    print("Results:", RESULTS_DIR)

    print("\nDecoder training completed.")
    print("Test set is not evaluated by this script.")


if __name__ == "__main__":
    main()