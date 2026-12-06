# -*- coding: utf-8 -*-
"""
Three-Tier Uncertainty-Gated Variant Generation & Top-K / Temperature Sampler
=============================================================================

Generates synthetic SARS-CoV-2 Spike coding variants seeded from Wuhan-Hu-1
(``NC_045512.2``) using the decoupled two-part inference architecture reported
in the study:

Part A — Three-Tier Positional Eligibility Gate (Logical OR):
    For every unfrozen nucleotide position ``t`` carrying seed base ``s_t``
    with predicted distribution ``p_t = softmax(z_t)``, position ``t`` becomes
    eligible for sampling if ANY of the following holds:
      (1) Disagreement : ``argmax(z_t) != s_t`` (learned Omicron consensus diverges)
      (2) Uncertainty  : ``p_t(s_t) < threshold`` (default ``0.99``)
      (3) Drift        : independent ``Bernoulli(p_drift)`` draw succeeds (default ``0.005``)

Part B — Canonical-Only Temperature-Scaled Top-K Replacement Sampler:
    At each eligible position, log-probabilities over the four canonical bases
    ``{A, C, G, T}`` are divided by temperature ``T``, restricted to the top-``K``
    candidates, re-normalized via numerically stable softmax, and sampled once.
    Start (``ATG``) and stop codons are frozen via ``--freeze_length 3``.

Examples:
    # Single regime (e.g., conservative K=2, T=1.0, 500 sequences):
    python src/inference.py \
        --seed_fasta data/reference/wuhan_hu_1_spike_NC_045512.2.fasta \
        --model_path runs/bilstm_run1/final_bilstm_model.keras \
        --vocab_json runs/bilstm_run1/vocab_mapping.json \
        --output_dir runs/generated \
        --top_k 2 --temperature 1.0 --num_sequences 500

    # All four study regimes (K in {2,4} x T in {1.0,1.7} -> 2,000 sequences):
    python src/inference.py \
        --seed_fasta data/reference/wuhan_hu_1_spike_NC_045512.2.fasta \
        --model_path runs/bilstm_run1/final_bilstm_model.keras \
        --vocab_json runs/bilstm_run1/vocab_mapping.json \
        --output_dir runs/generated \
        --all_regimes
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import (  # noqa: E402
    CANONICAL_BASES,
    build_masked_loss_and_metric,
    create_masked_input,
    decode_sequence,
    encode_sequence,
    get_canonical_token_ids,
    get_ignored_token_ids,
    load_config,
    load_vocabulary,
    read_fasta,
    set_global_seeds,
)


# ==============================================================================
# Section 1: Pure-NumPy Numerically Stable Three-Tier Gated Sampler
# ==============================================================================
def sample_top_k_canonical(
    row_probs: np.ndarray,
    canonical_ids: Sequence[int],
    top_k: int,
    temperature: float,
    rng: np.random.Generator,
) -> int:
    """Sample one canonical token ID via temperature-scaled top-K selection.

    Restricts candidates strictly to ``{A, C, G, T}`` so generated coding
    sequences never emit control tokens (``<PAD>``, ``<BOS>``, ``<EOS>``, ``<MASK>``)
    or IUPAC ambiguity codes.

    Parameters
    ----------
    row_probs : np.ndarray
        1-D probability vector of shape ``(vocab_size,)`` at position ``t``.
    canonical_ids : sequence of int
        Token IDs for A, C, G, T.
    top_k : int
        Number of highest-probability canonical bases retained (``1 <= K <= 4``).
    temperature : float
        Sampling temperature ``T > 0`` (higher values flatten the distribution).
    rng : np.random.Generator
        Reproducible NumPy random number generator.

    Returns
    -------
    int
        Selected canonical token ID.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    canon_probs = np.asarray(row_probs[list(canonical_ids)], dtype=np.float64)
    canon_probs = np.maximum(canon_probs, 1e-12)

    # Convert to log-probabilities, apply temperature scaling, and stabilize.
    scaled_logits = np.log(canon_probs) / temperature
    scaled_logits -= np.max(scaled_logits)

    k = min(int(top_k), scaled_logits.size)
    top_indices = np.argsort(scaled_logits)[::-1][:k]
    top_weights = np.exp(scaled_logits[top_indices])
    top_weights /= np.sum(top_weights)

    chosen_local = int(rng.choice(top_indices, p=top_weights))
    return int(canonical_ids[chosen_local])


def generate_gated_variant(
    probabilities: np.ndarray,
    seed_encoded: np.ndarray,
    eos_index: int,
    canonical_ids: Sequence[int],
    top_k: int,
    temperature: float,
    uncertainty_threshold: float = 0.99,
    drift_probability: float = 0.005,
    freeze_length: int = 3,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, int, int]:
    """Generate a single variant sequence under the three-tier eligibility gate.

    Parameters
    ----------
    probabilities : np.ndarray
        Model output probability matrix of shape ``(seq_len, vocab_size)``.
    seed_encoded : np.ndarray
        Encoded seed token array of shape ``(seq_len,)`` with ``<BOS>``/``<EOS>``.
    eos_index : int
        Index of ``<EOS>`` in ``seed_encoded``.
    canonical_ids : sequence of int
        Token IDs for canonical nucleotides A, C, G, T.
    top_k : int
        Top-K truncation width (e.g., 2 or 4).
    temperature : float
        Temperature scaling factor (e.g., 1.0 or 1.7).
    uncertainty_threshold : float, default=0.99
        Tier-2 probability cutoff below which a seed base becomes eligible.
    drift_probability : float, default=0.005
        Tier-3 independent per-position Bernoulli drift probability.
    freeze_length : int, default=3
        Number of 5' and 3' coding nucleotides preserved verbatim (start/stop codons).
    rng : np.random.Generator, optional
        Reproducible NumPy random generator.

    Returns
    -------
    final_ids : np.ndarray
        Generated encoded token array of shape ``(seq_len,)``.
    eligible_count : int
        Number of positions released by the three-tier gate.
    mutation_count : int
        Number of nucleotide substitutions relative to the seed.
    """
    if rng is None:
        rng = np.random.default_rng()

    final_ids = np.copy(seed_encoded)
    best_guess_ids = np.argmax(probabilities, axis=-1)

    start_pos = 1 + max(0, freeze_length)
    end_pos = max(start_pos, eos_index - max(0, freeze_length))

    # Pre-draw Tier-3 Bernoulli drift indicators across the unfrozen CDS span.
    span_len = end_pos - start_pos
    drift_draws = rng.random(span_len) < drift_probability

    eligible_count = 0
    mutation_count = 0

    for offset, pos in enumerate(range(start_pos, end_pos)):
        seed_base_id = int(seed_encoded[pos])
        best_guess_id = int(best_guess_ids[pos])
        seed_base_prob = float(probabilities[pos, seed_base_id])

        # Three-tier logical OR eligibility gate:
        is_disagreement = best_guess_id != seed_base_id            # Tier 1
        is_uncertain = seed_base_prob < uncertainty_threshold       # Tier 2
        is_drifted = bool(drift_draws[offset])                      # Tier 3

        if is_disagreement or is_uncertain or is_drifted:
            eligible_count += 1
            sampled_id = sample_top_k_canonical(
                probabilities[pos], canonical_ids, top_k, temperature, rng
            )
            final_ids[pos] = sampled_id
            if sampled_id != seed_base_id:
                mutation_count += 1
        else:
            # Fidelity position: retain seed nucleotide verbatim.
            final_ids[pos] = seed_base_id

    return final_ids, eligible_count, mutation_count


# ==============================================================================
# Section 2: Nucleotide Composition & Mutation Audit Helpers
# ==============================================================================
def analyze_variant_sequence(
    seed_seq: str,
    mutant_seq: str,
    freeze_length: int = 3,
) -> Tuple[Dict[str, float], List[str]]:
    """Compute AT/GC nucleotide composition percentages and nucleotide diff list."""
    total = max(1, len(mutant_seq))
    counts = Counter(mutant_seq)
    comp = {base: 100.0 * counts.get(base, 0) / total for base in ("A", "T", "G", "C")}
    canon_total = sum(counts.get(b, 0) for b in ("A", "T", "G", "C"))
    comp["Other"] = 100.0 * (len(mutant_seq) - canon_total) / total
    comp["AT_pct"] = comp["A"] + comp["T"]
    comp["GC_pct"] = comp["G"] + comp["C"]

    min_len = min(len(seed_seq), len(mutant_seq))
    mutations = [
        f"{seed_seq[i]}{i + 1}{mutant_seq[i]}"
        for i in range(freeze_length, max(freeze_length, min_len - freeze_length))
        if seed_seq[i] != mutant_seq[i]
    ]
    return comp, mutations


# ==============================================================================
# Section 3: Model Loading & Batch Library Generation
# ==============================================================================
def load_trained_model(model_path: Path, ignored_ids: Sequence[int]):
    """Load a saved ``.keras`` checkpoint (supports both new subclass and legacy checkpoints)."""
    import tensorflow as tf

    loss_fn, metric_fn = build_masked_loss_and_metric(ignored_ids)
    return tf.keras.models.load_model(
        model_path,
        custom_objects={
            "MaskedSparseCategoricalCrossentropy": type(loss_fn),
            "MaskedCanonicalAccuracy": type(metric_fn),
            "masked_sparse_cce": loss_fn,
            "masked_accuracy": metric_fn,
        },
        compile=False,
    )


def run_regime_generation(
    probabilities: np.ndarray,
    seed_seq: str,
    seed_id: str,
    seed_encoded: np.ndarray,
    eos_index: int,
    canonical_ids: Sequence[int],
    int_to_char: Dict[int, str],
    top_k: int,
    temperature: float,
    num_sequences: int,
    uncertainty_threshold: float,
    drift_probability: float,
    freeze_length: int,
    output_dir: Path,
    rng: np.random.Generator,
) -> Dict[str, object]:
    """Generate a full library for one ``(K, T)`` regime and export FASTA, CSV, and JSON."""
    regime_tag = f"K{top_k}_T{temperature:.1f}"
    fasta_out = output_dir / f"generated_{regime_tag}.fasta"
    csv_out = output_dir / f"generated_{regime_tag}_analysis.csv"
    summary_out = output_dir / f"generated_{regime_tag}_summary.json"

    analysis_rows: List[Dict[str, object]] = []
    mutation_counts: List[int] = []
    eligible_counts: List[int] = []
    unique_variants: set[str] = set()

    # Baseline seed record row.
    seed_comp, _ = analyze_variant_sequence(seed_seq, seed_seq, freeze_length=freeze_length)
    analysis_rows.append(
        {
            "Run": "Original_Seed",
            **{k: round(v, 3) for k, v in seed_comp.items()},
            "Eligible_Sites": 0,
            "Mutations": 0,
            "Mutation_List": "",
        }
    )

    with fasta_out.open("w", encoding="utf-8") as fasta_handle:
        for idx in range(1, num_sequences + 1):
            final_ids, eligible, mut_count = generate_gated_variant(
                probabilities=probabilities,
                seed_encoded=seed_encoded,
                eos_index=eos_index,
                canonical_ids=canonical_ids,
                top_k=top_k,
                temperature=temperature,
                uncertainty_threshold=uncertainty_threshold,
                drift_probability=drift_probability,
                freeze_length=freeze_length,
                rng=rng,
            )
            mutant_seq = decode_sequence(final_ids, int_to_char, stop_at_eos=True)
            unique_variants.add(mutant_seq)
            mutation_counts.append(mut_count)
            eligible_counts.append(eligible)

            comp, mut_list = analyze_variant_sequence(
                seed_seq, mutant_seq, freeze_length=freeze_length
            )
            run_label = f"{regime_tag}_Seq{idx}"
            analysis_rows.append(
                {
                    "Run": run_label,
                    **{k: round(v, 3) for k, v in comp.items()},
                    "Eligible_Sites": eligible,
                    "Mutations": mut_count,
                    "Mutation_List": ", ".join(mut_list[:10])
                    + (", ..." if len(mut_list) > 10 else ""),
                }
            )
            fasta_handle.write(
                f">gen_{run_label}_from_{seed_id} | MUTATIONS={mut_count} | ELIGIBLE={eligible}\n"
                f"{mutant_seq}\n"
            )

    fieldnames = [
        "Run", "A", "T", "G", "C", "Other", "AT_pct", "GC_pct",
        "Eligible_Sites", "Mutations", "Mutation_List",
    ]
    with csv_out.open("w", newline="", encoding="utf-8") as csv_handle:
        writer = csv.DictWriter(csv_handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(analysis_rows)

    mut_arr = np.asarray(mutation_counts, dtype=np.float64)
    elig_arr = np.asarray(eligible_counts, dtype=np.float64)
    summary = {
        "regime": regime_tag,
        "top_k": top_k,
        "temperature": temperature,
        "uncertainty_threshold": uncertainty_threshold,
        "drift_probability": drift_probability,
        "freeze_length": freeze_length,
        "num_sequences": num_sequences,
        "unique_sequences": len(unique_variants),
        "substitutions": {
            "mean": round(float(mut_arr.mean()), 3),
            "sd": round(float(mut_arr.std(ddof=1)) if len(mut_arr) > 1 else 0.0, 3),
            "min": int(mut_arr.min()),
            "max": int(mut_arr.max()),
        },
        "eligible_positions": {
            "mean": round(float(elig_arr.mean()), 2),
            "min": int(elig_arr.min()),
            "max": int(elig_arr.max()),
        },
        "mean_AT_pct": round(float(np.mean([r["AT_pct"] for r in analysis_rows[1:]])), 2),
        "mean_GC_pct": round(float(np.mean([r["GC_pct"] for r in analysis_rows[1:]])), 2),
        "fasta_path": str(fasta_out),
        "csv_path": str(csv_out),
    }
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"[{regime_tag}] Generated {num_sequences} seqs ({len(unique_variants)} unique) | "
        f"Mutations: mean={summary['substitutions']['mean']:.2f} "
        f"(range {summary['substitutions']['min']}–{summary['substitutions']['max']}) | "
        f"AT={summary['mean_AT_pct']:.2f}% -> {fasta_out}"
    )
    return summary


# ==============================================================================
# Section 4: Command-Line Interface
# ==============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Three-Tier Uncertainty-Gated Spike Variant Generator."
    )
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--seed_fasta", type=str, required=True, help="Seed FASTA (e.g., Wuhan-Hu-1).")
    parser.add_argument("--model_path", type=str, required=True, help="Trained .keras checkpoint path.")
    parser.add_argument("--vocab_json", type=str, required=True, help="vocab_mapping.json from training.")
    parser.add_argument("--output_dir", type=str, default="runs/generated", help="Output directory.")
    parser.add_argument("--top_k", type=int, default=2, help="Top-K candidate count (1–4).")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (> 0).")
    parser.add_argument("--num_sequences", type=int, default=None, help="Sequences per regime.")
    parser.add_argument("--uncertainty_threshold", type=float, default=None, help="Tier-2 threshold.")
    parser.add_argument("--drift_probability", type=float, default=None, help="Tier-3 Bernoulli drift p.")
    parser.add_argument("--freeze_length", type=int, default=None, help="5'/3' frozen bases (default: 3).")
    parser.add_argument(
        "--seed_mask_prob",
        type=float,
        default=None,
        help="Optional random canonical masking of seed prior to forward pass (default: 0.0).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for sampling.")
    parser.add_argument(
        "--all_regimes",
        action="store_true",
        help="Generate all four (K, T) regimes defined in config/default.yaml.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    inf_cfg = cfg["inference"]

    num_sequences = args.num_sequences if args.num_sequences is not None else int(inf_cfg["num_sequences"])
    threshold = (
        args.uncertainty_threshold
        if args.uncertainty_threshold is not None
        else float(inf_cfg["uncertainty_threshold"])
    )
    drift = (
        args.drift_probability
        if args.drift_probability is not None
        else float(inf_cfg["drift_probability"])
    )
    freeze_len = (
        args.freeze_length if args.freeze_length is not None else int(inf_cfg["freeze_length"])
    )
    seed_mask_prob = (
        args.seed_mask_prob if args.seed_mask_prob is not None else float(inf_cfg["seed_mask_prob"])
    )
    sampling_seed = args.seed if args.seed is not None else int(inf_cfg["sampling_seed"])

    set_global_seeds(sampling_seed)
    rng = np.random.default_rng(sampling_seed)

    # 1. Load vocabulary & trained model.
    _, char_to_int, int_to_char = load_vocabulary(args.vocab_json)
    canonical_ids = get_canonical_token_ids(char_to_int)
    ignored_ids = get_ignored_token_ids(char_to_int)
    model = load_trained_model(Path(args.model_path), ignored_ids)

    # 2. Load and encode seed sequence to exact model input length.
    seed_records = read_fasta(args.seed_fasta)
    if not seed_records:
        raise ValueError(f"No FASTA records found in {args.seed_fasta}")
    seed_id = seed_records[0][0].replace("/", "_").replace(":", "_")
    seed_seq = seed_records[0][1]

    padded_seq_len = int(model.input_shape[1]) if model.input_shape[1] else len(seed_seq) + 2
    seed_encoded = encode_sequence(seed_seq, char_to_int, padded_seq_len)
    eos_positions = np.where(seed_encoded == char_to_int["<EOS>"])[0]
    eos_index = int(eos_positions[0]) if len(eos_positions) > 0 else len(seed_seq) + 1

    # 3. Run single forward pass to compute position-wise probability distributions.
    input_batch = seed_encoded[np.newaxis, :]
    if seed_mask_prob > 0.0:
        input_batch = create_masked_input(
            input_batch, char_to_int["<MASK>"], canonical_ids, seed_mask_prob, rng=rng
        )
    probabilities = model.predict(input_batch, verbose=0)[0]

    # 4. Generate requested regime(s).
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    regimes = (
        [(int(r["top_k"]), float(r["temperature"])) for r in inf_cfg["regimes"]]
        if args.all_regimes
        else [(args.top_k, args.temperature)]
    )

    for top_k, temp in regimes:
        run_regime_generation(
            probabilities=probabilities,
            seed_seq=seed_seq,
            seed_id=seed_id,
            seed_encoded=seed_encoded,
            eos_index=eos_index,
            canonical_ids=canonical_ids,
            int_to_char=int_to_char,
            top_k=top_k,
            temperature=temp,
            num_sequences=num_sequences,
            uncertainty_threshold=threshold,
            drift_probability=drift,
            freeze_length=freeze_len,
            output_dir=output_dir,
            rng=rng,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
