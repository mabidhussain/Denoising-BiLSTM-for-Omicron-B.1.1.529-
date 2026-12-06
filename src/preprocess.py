# -*- coding: utf-8 -*-
"""
Genomic FASTA Quality Filtration & Deduplication Utility
========================================================

Filters reference-aligned SARS-CoV-2 Omicron (B.1.1.529) spike coding sequences
by exact sequence deduplication and maximum ambiguous-base fraction (<= 10%),
reproducing the n = 6,873 curated training corpus from aligned NCBI Virus +
GISAID spike CDS records.

Usage:
    python src/preprocess.py \
        --input_fasta  data/raw/spike_cds_aligned.fasta \
        --output_fasta data/raw/spike_dedup.fasta \
        --max_ambig_frac 0.10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import ambiguous_base_fraction, read_fasta, write_fasta  # noqa: E402


# ==============================================================================
# Section 1: Filtration & Exact Deduplication
# ==============================================================================
def filter_and_deduplicate(
    records: List[Tuple[str, str]],
    max_ambig_frac: float = 0.10,
    expected_length: int | None = None,
) -> Tuple[List[str], List[str], dict]:
    """Filter aligned nucleotide records by ambiguity threshold and exact uniqueness.

    Parameters
    ----------
    records : list of (str, str)
        ``(record_id, uppercase_sequence)`` tuples.
    max_ambig_frac : float, default=0.10
        Maximum tolerated fraction of non-ATGC characters.
    expected_length : int, optional
        If provided, discard sequences whose length differs from ``expected_length``.

    Returns
    -------
    kept_headers : list of str
        Headers of retained unique sequences.
    kept_sequences : list of str
        Retained unique uppercase sequences.
    stats : dict
        Summary counts of total, length-filtered, ambiguity-filtered, duplicate,
        and retained sequences.
    """
    seen: set[str] = set()
    kept_headers: List[str] = []
    kept_sequences: List[str] = []

    dropped_length = 0
    dropped_ambig = 0
    dropped_dup = 0

    for rec_id, raw_seq in records:
        seq = raw_seq.strip().upper()
        if expected_length is not None and len(seq) != expected_length:
            dropped_length += 1
            continue
        if ambiguous_base_fraction(seq) > max_ambig_frac:
            dropped_ambig += 1
            continue
        if seq in seen:
            dropped_dup += 1
            continue
        seen.add(seq)
        kept_headers.append(rec_id)
        kept_sequences.append(seq)

    stats = {
        "input_records": len(records),
        "dropped_length": dropped_length,
        "dropped_ambiguity": dropped_ambig,
        "dropped_duplicates": dropped_dup,
        "retained_unique": len(kept_sequences),
    }
    return kept_headers, kept_sequences, stats


# ==============================================================================
# Section 2: Command-Line Interface
# ==============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deduplicate and filter aligned Omicron spike CDS FASTA records."
    )
    parser.add_argument(
        "--input_fasta",
        type=str,
        required=True,
        help="Path to aligned spike CDS FASTA file.",
    )
    parser.add_argument(
        "--output_fasta",
        type=str,
        required=True,
        help="Destination path for curated, deduplicated FASTA file.",
    )
    parser.add_argument(
        "--max_ambig_frac",
        type=float,
        default=0.10,
        help="Maximum allowed fraction of non-ATGC characters (default: 0.10).",
    )
    parser.add_argument(
        "--expected_length",
        type=int,
        default=None,
        help="Optional exact CDS length filter (e.g., 3822 for Wuhan-Hu-1 Spike).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = read_fasta(args.input_fasta)
    headers, sequences, stats = filter_and_deduplicate(
        records,
        max_ambig_frac=args.max_ambig_frac,
        expected_length=args.expected_length,
    )
    write_fasta(sequences, args.output_fasta, headers=headers)

    print("=== Spike CDS Filtration & Deduplication Summary ===")
    for key, val in stats.items():
        print(f"  {key:20s}: {val}")
    print(f"  {'output_fasta':20s}: {args.output_fasta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
