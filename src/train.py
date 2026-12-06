# -*- coding: utf-8 -*-
"""
Unified Training & Benchmarking Pipeline (BiLSTM, Unidirectional LSTM, GRU)
===========================================================================

Trains and evaluates a bottleneck-free masked-reconstruction recurrent neural
network on full-length SARS-CoV-2 Omicron (B.1.1.529) spike coding sequences.

Key Features:
- Supports all three benchmarked architectures: ``bilstm``, ``lstm``, ``gru``.
- Zero hardcoded paths or hyperparameters: loads defaults from ``config/default.yaml``
  and allows full command-line overrides.
- Supports ``--load_splits_dir`` so matched LSTM and GRU baselines train on the
  exact same 80:10:10 split and vocabulary built during BiLSTM Run 1.
- Saves all reproducibility artifacts: FASTA splits, encoded ``.npz`` arrays,
  ``vocab_mapping.json``, ``epoch_results.csv``, ``metrics.json``,
  ``test_predictions.npz``, canonical base confusion matrix, classification
  report, training history plot, and the serialized ``.keras`` checkpoint.

Examples:
    # 1. Train proposed BiLSTM (Run 1, seed 42) from curated FASTA:
    python src/train.py \
        --config config/default.yaml \
        --architecture bilstm \
        --fasta_path data/raw/spike_dedup.fasta \
        --run_dir runs/bilstm_run1 \
        --seed 42

    # 2. Train matched LSTM baseline on the exact same Run 1 splits:
    python src/train.py \
        --config config/default.yaml \
        --architecture lstm \
        --load_splits_dir runs/bilstm_run1 \
        --run_dir runs/lstm_run1 \
        --seed 42

    # 3. Train matched GRU baseline on the exact same Run 1 splits:
    python src/train.py \
        --config config/default.yaml \
        --architecture gru \
        --load_splits_dir runs/bilstm_run1 \
        --run_dir runs/gru_run1 \
        --seed 42
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import (  # noqa: E402
    CANONICAL_BASES,
    build_sequence_model,
    build_vocabulary,
    compute_steps_per_epoch,
    create_masked_input,
    encode_sequence,
    get_canonical_token_ids,
    get_ignored_token_ids,
    load_config,
    load_vocabulary,
    read_fasta,
    save_vocabulary,
    set_global_seeds,
    write_fasta,
)


# ==============================================================================
# Section 1: Run-Scoped Logger (No Global Mutable State)
# ==============================================================================
class RunLogger:
    """Timestamped file + console logger bound to a specific run directory."""

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, message: str, also_print: bool = True) -> None:
        timestamp = datetime.datetime.now().isoformat(timespec="seconds")
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{timestamp} - {message}\n")
        if also_print:
            print(message)


# ==============================================================================
# Section 2: Data Splitting, Encoding, and Split Reuse
# ==============================================================================
def prepare_dataset_from_fasta(
    fasta_path: Path,
    run_dir: Path,
    val_fraction: float,
    test_fraction: float,
    seed: int,
    logger: RunLogger,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], Dict[str, int]]:
    """Load FASTA, deduplicate, perform 80:10:10 split, build train-only vocab, and encode."""
    logger.log("--- [Step 1] Data Loading, Deduplication & 80/10/10 Split ---")
    records = read_fasta(fasta_path)
    unique_sequences = sorted({seq for _, seq in records if seq})
    if len(unique_sequences) < 3:
        raise ValueError(
            f"Need at least 3 unique sequences to form train/val/test splits, found {len(unique_sequences)}."
        )

    # Reproducible permutation prior to stratified random split (matches Colab notebook).
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique_sequences))
    unique_sequences = [unique_sequences[i] for i in order]

    held_out_fraction = val_fraction + test_fraction
    train_seqs, temp_seqs = train_test_split(
        unique_sequences, test_size=held_out_fraction, random_state=seed
    )
    relative_test = test_fraction / held_out_fraction
    val_seqs, test_seqs = train_test_split(
        temp_seqs, test_size=relative_test, random_state=seed
    )

    logger.log(
        f"Data segregated: Train={len(train_seqs)}, Val={len(val_seqs)}, Test={len(test_seqs)}"
    )

    # Persist human-readable FASTA splits for downstream audits and reuse.
    write_fasta(train_seqs, run_dir / "train_split.fasta", prefix="train")
    write_fasta(val_seqs, run_dir / "val_split.fasta", prefix="val")
    write_fasta(test_seqs, run_dir / "test_split.fasta", prefix="test")

    # Build vocabulary strictly from training split (prevents val/test leakage).
    full_vocab, char_to_int, _ = build_vocabulary(train_seqs)
    save_vocabulary(char_to_int, run_dir / "vocab_mapping.json")
    logger.log(f"Train-only vocabulary saved (size={len(full_vocab)}).")

    # Encode sequences with <BOS> and <EOS> boundaries (max_len + 2).
    max_cds_len = max(len(s) for s in (train_seqs + val_seqs + test_seqs))
    padded_seq_len = max_cds_len + 2

    x_train = np.asarray(
        [encode_sequence(s, char_to_int, padded_seq_len) for s in train_seqs],
        dtype=np.int32,
    )
    x_val = np.asarray(
        [encode_sequence(s, char_to_int, padded_seq_len) for s in val_seqs],
        dtype=np.int32,
    )
    x_test = np.asarray(
        [encode_sequence(s, char_to_int, padded_seq_len) for s in test_seqs],
        dtype=np.int32,
    )

    npz_path = run_dir / "encoded_arrays.npz"
    np.savez_compressed(npz_path, xtrain=x_train, xval=x_val, xtest=x_test)
    logger.log(
        f"Encoded arrays saved to {npz_path} (padded_seq_len={padded_seq_len})."
    )
    return x_train, x_val, x_test, full_vocab, char_to_int


def load_existing_splits(
    splits_dir: Path,
    run_dir: Path,
    logger: RunLogger,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], Dict[str, int]]:
    """Reuse pre-encoded splits and vocabulary (e.g., for matched LSTM/GRU Run 1)."""
    logger.log(f"--- [Step 1] Loading Shared Splits from {splits_dir} ---")
    vocab_path = splits_dir / "vocab_mapping.json"
    npz_path = splits_dir / "encoded_arrays.npz"

    full_vocab, char_to_int, _ = load_vocabulary(vocab_path)
    save_vocabulary(char_to_int, run_dir / "vocab_mapping.json")

    bundle = np.load(npz_path)
    x_train = bundle["xtrain"]
    x_val = bundle["xval"]
    x_test = bundle["xtest"]
    logger.log(
        f"Loaded shared arrays: Train={x_train.shape}, Val={x_val.shape}, Test={x_test.shape}, "
        f"Vocab={len(full_vocab)}"
    )
    return x_train, x_val, x_test, full_vocab, char_to_int


# ==============================================================================
# Section 3: Evaluation, Confusion Matrix & Training Curve Plotting
# ==============================================================================
def evaluate_and_plot_confusion_matrix(
    model,
    x_test_masked: np.ndarray,
    y_test_orig: np.ndarray,
    char_to_int: Dict[str, int],
    architecture: str,
    run_dir: Path,
    batch_size: int,
    show_plots: bool,
    logger: RunLogger,
) -> Dict[str, object]:
    """Compute canonical-base confusion matrix, per-base recall, and save artifacts."""
    import matplotlib

    if not show_plots:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logger.log("--- [Step 4] Held-Out Test Confusion Matrix & Classification Report ---")
    y_pred_probs = model.predict(x_test_masked, batch_size=batch_size, verbose=0)
    y_pred_classes = np.argmax(y_pred_probs, axis=-1)

    target_bases = [b for b in ("A", "T", "G", "C") if b in char_to_int]
    target_indices = [char_to_int[b] for b in target_bases]

    y_true_flat = y_test_orig.reshape(-1)
    y_pred_flat = y_pred_classes.reshape(-1)
    keep_mask = np.isin(y_true_flat, target_indices)

    y_true_canon = y_true_flat[keep_mask]
    y_pred_canon = y_pred_flat[keep_mask]

    # Save compact canonical test predictions for offline statistical verification.
    np.savez_compressed(
        run_dir / "test_predictions.npz",
        y_true=y_true_canon.astype(np.int16),
        y_pred=y_pred_canon.astype(np.int16),
    )

    cm = confusion_matrix(y_true_canon, y_pred_canon, labels=target_indices)
    report_str = classification_report(
        y_true_canon,
        y_pred_canon,
        labels=target_indices,
        target_names=target_bases,
        digits=4,
        zero_division=0,
    )
    (run_dir / "classification_report.txt").write_text(report_str, encoding="utf-8")
    logger.log("\nClassification Report (Canonical Bases Only):\n" + report_str)

    # Plot publication-ready confusion matrix heatmap (no hard seaborn dependency).
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(target_bases)),
        yticks=np.arange(len(target_bases)),
        xticklabels=target_bases,
        yticklabels=target_bases,
        xlabel="Predicted Nucleotide",
        ylabel="Actual Nucleotide",
        title=f"{architecture.upper()} Held-Out Test Confusion Matrix (Canonical Bases)",
    )
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=10,
            )
    plt.tight_layout()
    cm_path = run_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    if show_plots:
        plt.show()
    plt.close(fig)
    logger.log(f"Confusion matrix figure saved to {cm_path}")

    per_base_recall = {
        base: float(cm[i, i] / cm[i].sum()) if cm[i].sum() > 0 else 0.0
        for i, base in enumerate(target_bases)
    }
    return {
        "target_bases": target_bases,
        "confusion_matrix": cm.tolist(),
        "per_base_recall": per_base_recall,
        "total_canonical_test_bases": int(y_true_canon.size),
    }


def plot_training_history(
    history_dict: Dict[str, List[float]],
    architecture: str,
    run_dir: Path,
    show_plots: bool,
    logger: RunLogger,
) -> None:
    """Save training/validation masked accuracy and masked SCCE loss curves."""
    import matplotlib

    if not show_plots:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    acc_key = "masked_accuracy"
    val_acc_key = f"val_{acc_key}"
    if acc_key in history_dict:
        ax1.plot(history_dict[acc_key], label="Train Accuracy", color="#1f77b4", lw=2)
    if val_acc_key in history_dict:
        ax1.plot(history_dict[val_acc_key], label="Val Accuracy", color="#ff7f0e", lw=2)
    ax1.set_title(f"{architecture.upper()} Masked Reconstruction Accuracy", fontsize=13, weight="bold")
    ax1.set_ylabel("Canonical Accuracy")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(history_dict.get("loss", []), label="Train Loss", color="#1f77b4", lw=2)
    ax2.plot(history_dict.get("val_loss", []), label="Val Loss", color="#ff7f0e", lw=2)
    ax2.set_title(f"{architecture.upper()} Masked SCCE Loss", fontsize=13, weight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plot_path = run_dir / "training_history_plot.png"
    plt.savefig(plot_path, dpi=300)
    if show_plots:
        plt.show()
    plt.close(fig)
    logger.log(f"Training curves saved to {plot_path}")


# ==============================================================================
# Section 4: Command-Line Interface & Main Training Orchestrator
# ==============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and benchmark masked-reconstruction BiLSTM, LSTM, or GRU models."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml).",
    )
    parser.add_argument(
        "--architecture",
        type=str,
        choices=["bilstm", "lstm", "gru"],
        default=None,
        help="Model architecture to train (overrides config.model.architecture).",
    )
    parser.add_argument(
        "--fasta_path",
        type=str,
        default=None,
        help="Path to curated spike CDS FASTA file (required unless --load_splits_dir is set).",
    )
    parser.add_argument(
        "--load_splits_dir",
        type=str,
        default=None,
        help="Directory containing pre-built encoded_arrays.npz and vocab_mapping.json.",
    )
    parser.add_argument(
        "--run_dir",
        type=str,
        default=None,
        help="Output directory for checkpoints, logs, and plots.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed (e.g., 42, 43, 44).")
    parser.add_argument("--epochs", type=int, default=None, help="Maximum training epochs.")
    parser.add_argument("--batch_size", type=int, default=None, help="Mini-batch size.")
    parser.add_argument("--learning_rate", type=float, default=None, help="Initial AdamW LR.")
    parser.add_argument("--weight_decay", type=float, default=None, help="AdamW weight decay.")
    parser.add_argument("--mask_prob", type=float, default=None, help="Canonical masking ratio.")
    parser.add_argument("--embed_dim", type=int, default=None, help="Token embedding dimension.")
    parser.add_argument("--units", type=int, default=None, help="Recurrent hidden units.")
    parser.add_argument("--dropout", type=float, default=None, help="Post-recurrent dropout rate.")
    parser.add_argument("--patience", type=int, default=None, help="EarlyStopping patience.")
    parser.add_argument("--clipnorm", type=float, default=None, help="Global L2 gradient clipnorm.")
    parser.add_argument(
        "--show_plots",
        action="store_true",
        help="Display interactive matplotlib windows (off by default for headless runs).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)

    # Resolve all parameters cleanly (CLI overrides YAML defaults).
    arch = (args.architecture or cfg["model"]["architecture"]).lower()
    seed = args.seed if args.seed is not None else int(cfg["training"]["random_seed"])
    epochs = args.epochs if args.epochs is not None else int(cfg["training"]["epochs"])
    batch_size = args.batch_size if args.batch_size is not None else int(cfg["training"]["batch_size"])
    lr = args.learning_rate if args.learning_rate is not None else float(cfg["training"]["learning_rate"])
    weight_decay = args.weight_decay if args.weight_decay is not None else float(cfg["training"]["weight_decay"])
    mask_prob = args.mask_prob if args.mask_prob is not None else float(cfg["training"]["masking_probability"])
    embed_dim = args.embed_dim if args.embed_dim is not None else int(cfg["model"]["embed_dim"])
    units = args.units if args.units is not None else int(cfg["model"]["recurrent_units"])
    dropout = args.dropout if args.dropout is not None else float(cfg["model"]["dropout_rate"])
    patience = args.patience if args.patience is not None else int(cfg["training"]["early_stopping_patience"])
    clipnorm = args.clipnorm if args.clipnorm is not None else float(cfg["training"]["clipnorm"])
    lr_alpha = float(cfg["training"]["lr_schedule_alpha"])
    val_frac = float(cfg["data"]["val_fraction"])
    test_frac = float(cfg["data"]["test_fraction"])

    run_dir = Path(args.run_dir or Path(cfg["output"]["run_dir"]) / f"{arch}_seed{seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(run_dir / "training_log.txt")

    set_global_seeds(seed)
    logger.log(f"=== [START] Masked-Reconstruction Training ({arch.upper()}, seed={seed}) ===")

    # Step 1: Load or create 80/10/10 encoded dataset splits.
    if args.load_splits_dir:
        x_train, x_val, x_test, full_vocab, char_to_int = load_existing_splits(
            Path(args.load_splits_dir), run_dir, logger
        )
    else:
        fasta_path = Path(args.fasta_path or cfg["data"]["fasta_path"])
        x_train, x_val, x_test, full_vocab, char_to_int = prepare_dataset_from_fasta(
            fasta_path, run_dir, val_frac, test_frac, seed, logger
        )

    vocab_size = len(full_vocab)
    padded_seq_len = int(x_train.shape[1])
    canonical_ids = get_canonical_token_ids(char_to_int)
    ignored_ids = get_ignored_token_ids(char_to_int)
    mask_token_id = char_to_int["<MASK>"]

    # Step 2: Apply fixed canonical masking per split using reproducible RNG.
    logger.log(f"--- [Step 2] Applying {mask_prob * 100:.1f}% Canonical Nucleotide Masking ---")
    mask_rng = np.random.default_rng(seed)
    x_train_masked = create_masked_input(x_train, mask_token_id, canonical_ids, mask_prob, rng=mask_rng)
    x_val_masked = create_masked_input(x_val, mask_token_id, canonical_ids, mask_prob, rng=mask_rng)
    x_test_masked = create_masked_input(x_test, mask_token_id, canonical_ids, mask_prob, rng=mask_rng)

    # Step 3: Build, summarize, and train model.
    import tensorflow as tf

    steps_per_epoch = compute_steps_per_epoch(len(x_train), batch_size)
    total_train_steps = steps_per_epoch * epochs

    model = build_sequence_model(
        architecture=arch,
        seq_len=padded_seq_len,
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        recurrent_units=units,
        dropout_rate=dropout,
        learning_rate=lr,
        weight_decay=weight_decay,
        clipnorm=clipnorm,
        lr_schedule_alpha=lr_alpha,
        total_train_steps=total_train_steps,
        ignored_token_ids=ignored_ids,
    )
    logger.log(
        f"Model built: {model.name} | trainable_params={model.count_params():,} | "
        f"steps_per_epoch={steps_per_epoch} | total_decay_steps={total_train_steps}"
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.CSVLogger(str(run_dir / "epoch_results.csv"), append=False),
    ]

    logger.log("--- [Step 3] Training Model ---")
    start_time = time.time()
    history = model.fit(
        x_train_masked,
        x_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_val_masked, x_val),
        callbacks=callbacks,
        verbose=1,
    )
    elapsed_sec = time.time() - start_time

    # Save trained checkpoint.
    model_path = run_dir / f"final_{arch}_model.keras"
    model.save(model_path)
    logger.log(f"Trained model saved to {model_path} ({elapsed_sec:.1f}s)")

    # Step 4: Evaluate all three splits and generate diagnostic artifacts.
    split_scores = {}
    for split_name, (x_in, y_true) in (
        ("train", (x_train_masked, x_train)),
        ("val", (x_val_masked, x_val)),
        ("test", (x_test_masked, x_test)),
    ):
        loss_val, acc_val = model.evaluate(x_in, y_true, batch_size=batch_size, verbose=0)
        split_scores[split_name] = {
            "loss": float(loss_val),
            "masked_accuracy": float(acc_val),
        }
        logger.log(
            f"  {split_name.upper():5s} | loss={loss_val:.5f} | masked_accuracy={acc_val:.5f}"
        )

    cm_summary = evaluate_and_plot_confusion_matrix(
        model, x_test_masked, x_test, char_to_int, arch, run_dir, batch_size, args.show_plots, logger
    )
    plot_training_history(history.history, arch, run_dir, args.show_plots, logger)

    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    metrics_payload = {
        "architecture": arch,
        "seed": seed,
        "trainable_parameters": int(model.count_params()),
        "vocab_size": vocab_size,
        "padded_seq_len": padded_seq_len,
        "epochs_executed": len(history.history["loss"]),
        "best_epoch_by_val_loss": best_epoch,
        "training_seconds": round(elapsed_sec, 2),
        "hyperparameters": {
            "embed_dim": embed_dim,
            "recurrent_units": units,
            "dropout_rate": dropout,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "clipnorm": clipnorm,
            "lr_schedule_alpha": lr_alpha,
            "early_stopping_patience": patience,
            "masking_probability": mask_prob,
        },
        "scores": split_scores,
        "test_confusion": cm_summary,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    logger.log("=== [END] Training Pipeline Completed Successfully ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
