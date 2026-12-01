# -*- coding: utf-8 -*-
"""Core shared utilities for masked-reconstruction SARS-CoV-2 Omicron spike modeling.

Centralizes YAML config loading, deterministic seeding, FASTA I/O, leakage-free
train-only vocabulary construction, bounded integer encoding/decoding, canonical-only
masking, module-level Keras 3-serializable masked SCCE loss/metric, and unified
BiLSTM (169,841 params), LSTM (85,233 params), and GRU (65,009 params) builders.
"""
from __future__ import annotations
import json, os, random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np

# Section 1: Vocabulary & Biological Constants
CANONICAL_BASES: Tuple[str, ...] = ("A", "C", "G", "T")
SPECIAL_TOKENS: Tuple[str, ...] = ("<PAD>", "<BOS>", "<EOS>", "<MASK>")
IUPAC_AMBIGUOUS_CODES: Tuple[str, ...] = ("N", "R", "Y", "K", "M", "S", "W", "B", "D", "H", "V")


# Section 2: Configuration & Deterministic Seeding
def load_config(config_path: str | os.PathLike) -> Dict[str, Any]:
    """Load experiment configuration from a YAML file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    import yaml
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def set_global_seeds(seed: int) -> None:
    """Seed Python, NumPy, and (if installed) TensorFlow/Keras RNGs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        if hasattr(tf.keras.utils, "set_random_seed"):
            tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass


# Section 3: Pure-Python Streaming FASTA I/O
def read_fasta(fasta_path: str | os.PathLike) -> List[Tuple[str, str]]:
    """Read uppercase (record_id, sequence) tuples from a FASTA file."""
    path = Path(fasta_path)
    if not path.exists():
        raise FileNotFoundError(f"FASTA file not found: {path}")
    records: List[Tuple[str, str]] = []
    cur_id: Optional[str] = None
    chunks: List[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    records.append((cur_id, "".join(chunks).upper()))
                cur_id = line[1:].split()[0] if line[1:].strip() else f"seq_{len(records)}"
                chunks = []
            else:
                chunks.append(line)
    if cur_id is not None:
        records.append((cur_id, "".join(chunks).upper()))
    return records


def write_fasta(
    sequences: Sequence[str],
    output_path: str | os.PathLike,
    prefix: str = "seq",
    headers: Optional[Sequence[str]] = None,
    line_width: int = 70,
) -> None:
    """Write line-wrapped FASTA records, creating parent folders if needed."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for idx, seq in enumerate(sequences):
            hdr = headers[idx] if headers is not None else f"{prefix}_{idx}"
            fh.write(f">{hdr}\n")
            if line_width > 0:
                for start in range(0, len(seq), line_width):
                    fh.write(seq[start : start + line_width] + "\n")
            else:
                fh.write(seq + "\n")


def ambiguous_base_fraction(sequence: str) -> float:
    """Return fraction of characters outside canonical {A, C, G, T}."""
    if not sequence:
        return 1.0
    return sum(1 for ch in sequence.upper() if ch not in CANONICAL_BASES) / len(sequence)


# Section 4: Leakage-Free Vocabulary Construction & Persistence
def build_vocabulary(train_sequences: Sequence[str]) -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    """Build token vocabulary strictly from training sequences (<PAD> fixed at index 0)."""
    observed = sorted({ch for seq in train_sequences for ch in seq.upper()})
    full_vocab = list(SPECIAL_TOKENS) + [ch for ch in observed if ch not in SPECIAL_TOKENS]
    full_vocab.remove("<PAD>")
    full_vocab.insert(0, "<PAD>")
    char_to_int = {tok: idx for idx, tok in enumerate(full_vocab)}
    int_to_char = {idx: tok for tok, idx in char_to_int.items()}
    return full_vocab, char_to_int, int_to_char


def save_vocabulary(char_to_int: Dict[str, int], vocab_path: str | os.PathLike) -> None:
    path = Path(vocab_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(char_to_int, indent=2), encoding="utf-8")


def load_vocabulary(vocab_path: str | os.PathLike) -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    path = Path(vocab_path)
    if not path.exists():
        raise FileNotFoundError(f"Vocabulary JSON not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    char_to_int = {str(k): int(v) for k, v in raw.items()}
    int_to_char = {v: k for k, v in char_to_int.items()}
    full_vocab = [int_to_char[i] for i in range(len(char_to_int))]
    return full_vocab, char_to_int, int_to_char


def get_canonical_token_ids(char_to_int: Dict[str, int]) -> List[int]:
    """Return sorted token IDs for {A, C, G, T}."""
    return sorted(char_to_int[b] for b in CANONICAL_BASES if b in char_to_int)


def get_ignored_token_ids(char_to_int: Dict[str, int]) -> List[int]:
    """Return all non-canonical token IDs excluded from masked loss/accuracy.

    Excludes <PAD>, <BOS>, <EOS>, <MASK>, and IUPAC ambiguity symbols so
    loss and accuracy are evaluated strictly on canonical bases.
    """
    return sorted({idx for tok, idx in char_to_int.items() if tok not in CANONICAL_BASES})


# Section 5: Sequence Encoding, Decoding & Canonical Masking
def encode_sequence(sequence_string: str, char_to_int: Dict[str, int], max_len: int) -> np.ndarray:
    """Encode nucleotide string into fixed-length [<BOS>, ..., <EOS>, <PAD>...] int32 array."""
    if max_len < 2:
        raise ValueError(f"max_len must be >= 2, got {max_len}")
    encoded = np.full(max_len, char_to_int["<PAD>"], dtype=np.int32)
    encoded[0] = char_to_int["<BOS>"]
    usable = sequence_string.upper()[: max_len - 2]
    mask_id = char_to_int["<MASK>"]
    for idx, ch in enumerate(usable):
        encoded[idx + 1] = char_to_int.get(ch, mask_id)
    encoded[len(usable) + 1] = char_to_int["<EOS>"]
    return encoded


def decode_sequence(token_ids: Iterable[int], int_to_char: Dict[int, str], stop_at_eos: bool = True) -> str:
    """Decode integer token IDs back into a nucleotide string."""
    specials = set(SPECIAL_TOKENS)
    out: List[str] = []
    for tid in token_ids:
        tok = int_to_char.get(int(tid), "")
        if stop_at_eos and tok == "<EOS>":
            break
        if tok and tok not in specials:
            out.append(tok)
    return "".join(out)


def create_masked_input(
    sequences: np.ndarray,
    mask_token_id: int,
    canonical_ids: Sequence[int],
    mask_prob: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Corrupt mask_prob of canonical base positions with <MASK> (special/IUPAC untouched)."""
    if not 0.0 <= mask_prob <= 1.0:
        raise ValueError(f"mask_prob must be in [0, 1], got {mask_prob}")
    corrupted = np.copy(sequences)
    if mask_prob == 0.0:
        return corrupted
    is_canon = np.isin(corrupted, list(canonical_ids))
    draws = rng.random(corrupted.shape) if rng is not None else np.random.rand(*corrupted.shape)
    corrupted[is_canon & (draws < mask_prob)] = mask_token_id
    return corrupted


def compute_steps_per_epoch(num_train_samples: int, batch_size: int) -> int:
    """Return floor steps/epoch for CosineDecay (171 for n=5,498, B=32)."""
    return max(1, num_train_samples // batch_size)


# Section 6: Single-Registration Keras 3 Loss, Metric & Model Builder
_KERAS_CUSTOM_CLASSES: Optional[Tuple[type, type]] = None


def _get_keras_custom_classes():
    """Register custom Keras Loss and Metric classes once per interpreter session."""
    global _KERAS_CUSTOM_CLASSES
    if _KERAS_CUSTOM_CLASSES is not None:
        return _KERAS_CUSTOM_CLASSES
    import tensorflow as tf

    @tf.keras.utils.register_keras_serializable(package="omicron_bilstm")
    class MaskedSparseCategoricalCrossentropy(tf.keras.losses.Loss):
        def __init__(self, ignored_ids: Sequence[int] = (), name: str = "masked_sparse_cce", **kwargs):
            super().__init__(name=name, **kwargs)
            self.ignored_ids = [int(i) for i in ignored_ids]
            self._base_loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False, reduction="none")

        def call(self, y_true, y_pred):
            per_pos = self._base_loss(y_true, y_pred)
            if not self.ignored_ids:
                return tf.reduce_mean(per_pos)
            yt = tf.cast(y_true, tf.int32)
            ign = tf.constant(self.ignored_ids, dtype=tf.int32)
            valid = tf.cast(tf.logical_not(tf.reduce_any(tf.equal(yt[..., tf.newaxis], ign), axis=-1)), per_pos.dtype)
            return tf.math.divide_no_nan(tf.reduce_sum(per_pos * valid), tf.reduce_sum(valid))

        def get_config(self) -> Dict[str, Any]:
            cfg = super().get_config()
            cfg.update({"ignored_ids": self.ignored_ids})
            return cfg

    @tf.keras.utils.register_keras_serializable(package="omicron_bilstm")
    class MaskedCanonicalAccuracy(tf.keras.metrics.Metric):
        def __init__(self, ignored_ids: Sequence[int] = (), name: str = "masked_accuracy", **kwargs):
            super().__init__(name=name, **kwargs)
            self.ignored_ids = [int(i) for i in ignored_ids]
            self.correct = self.add_weight(name="correct", initializer="zeros")
            self.total = self.add_weight(name="total", initializer="zeros")

        def update_state(self, y_true, y_pred, sample_weight=None):
            yt = tf.cast(y_true, tf.int32)
            yp = tf.cast(tf.argmax(y_pred, axis=-1), tf.int32)
            matches = tf.cast(tf.equal(yt, yp), tf.float32)
            if self.ignored_ids:
                ign = tf.constant(self.ignored_ids, dtype=tf.int32)
                valid = tf.cast(tf.logical_not(tf.reduce_any(tf.equal(yt[..., tf.newaxis], ign), axis=-1)), tf.float32)
            else:
                valid = tf.ones_like(matches, dtype=tf.float32)
            if sample_weight is not None:
                valid *= tf.cast(sample_weight, tf.float32)
            self.correct.assign_add(tf.reduce_sum(matches * valid))
            self.total.assign_add(tf.reduce_sum(valid))

        def result(self):
            return tf.math.divide_no_nan(self.correct, self.total)

        def reset_state(self):
            self.correct.assign(0.0)
            self.total.assign(0.0)

        def get_config(self) -> Dict[str, Any]:
            cfg = super().get_config()
            cfg.update({"ignored_ids": self.ignored_ids})
            return cfg

    _KERAS_CUSTOM_CLASSES = (MaskedSparseCategoricalCrossentropy, MaskedCanonicalAccuracy)
    return _KERAS_CUSTOM_CLASSES


def build_masked_loss_and_metric(ignored_token_ids: Sequence[int]):
    """Instantiate canonical-only masked SCCE loss and masked accuracy metric."""
    loss_cls, metric_cls = _get_keras_custom_classes()
    ign = sorted({int(i) for i in ignored_token_ids})
    return loss_cls(ignored_ids=ign), metric_cls(ignored_ids=ign)


def build_sequence_model(
    architecture: str, seq_len: int, vocab_size: int, embed_dim: int,
    recurrent_units: int, dropout_rate: float, learning_rate: float,
    weight_decay: float, clipnorm: float, lr_schedule_alpha: float,
    total_train_steps: int, ignored_token_ids: Sequence[int],
):
    """Build and compile BiLSTM (169,841), LSTM (85,233), or GRU (65,009) model."""
    import tensorflow as tf
    from tensorflow.keras import layers

    arch = architecture.strip().lower()
    if arch not in {"bilstm", "lstm", "gru"}:
        raise ValueError(f"Unsupported architecture '{architecture}'. Choose: bilstm, lstm, gru.")

    inputs = layers.Input(shape=(seq_len,), dtype="int32", name="inputs")
    x = layers.Embedding(vocab_size, embed_dim, mask_zero=False, name="nucleotide_embedding")(inputs)
    x = layers.LayerNormalization(name="embedding_layernorm")(x)
    if arch == "bilstm":
        x = layers.Bidirectional(layers.LSTM(recurrent_units, return_sequences=True), name="bidirectional_lstm")(x)
    elif arch == "lstm":
        x = layers.LSTM(recurrent_units, return_sequences=True, name="unidirectional_lstm")(x)
    else:
        x = layers.GRU(recurrent_units, return_sequences=True, name="unidirectional_gru")(x)
    x = layers.Dropout(dropout_rate, name="recurrent_dropout")(x)
    outputs = layers.Dense(vocab_size, activation="softmax", name="token_probabilities")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=f"masked_reconstruction_{arch}")
    lr_sched = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=learning_rate, decay_steps=max(1, total_train_steps), alpha=lr_schedule_alpha
    )
    opt = tf.keras.optimizers.AdamW(learning_rate=lr_sched, weight_decay=weight_decay, clipnorm=clipnorm)
    loss_fn, metric_fn = build_masked_loss_and_metric(ignored_token_ids)
    model.compile(optimizer=opt, loss=loss_fn, metrics=[metric_fn])
    return model
