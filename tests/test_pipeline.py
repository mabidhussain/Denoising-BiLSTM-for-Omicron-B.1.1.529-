# -*- coding: utf-8 -*-
"""Unit tests for tokenization, masking, model parameter counts, and affinity tables."""
from __future__ import annotations
import csv, sys
from pathlib import Path
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
import core  # noqa: E402


def test_vocab_leakage_free_and_pad_zero():
    vocab, c2i, i2c = core.build_vocabulary(["ATGCGATCG", "ATGCNATCG"])
    assert vocab[0] == "<PAD>" and c2i["<PAD>"] == 0
    assert "R" not in c2i and i2c[c2i["A"]] == "A"


def test_oov_mask_token_ignored_in_supervision():
    _, c2i, _ = core.build_vocabulary(["ATGCGATCG", "ATGCNATCG"])
    ignored = core.get_ignored_token_ids(c2i)
    enc = core.encode_sequence("ATGRGATCG", c2i, max_len=11)
    assert enc[4] == c2i["<MASK>"]
    assert c2i["<MASK>"] in ignored
    for b in core.CANONICAL_BASES:
        assert c2i[b] not in ignored


def test_encode_decode_and_canonical_masking():
    _, c2i, i2c = core.build_vocabulary(["ATGCN"])
    arr = core.encode_sequence("ATGCN", c2i, max_len=9)
    assert core.decode_sequence(arr, i2c) == "ATGCN"
    masked = core.create_masked_input(arr[None, :], c2i["<MASK>"], core.get_canonical_token_ids(c2i), 1.0, np.random.default_rng(42))
    assert masked[0, 0] == c2i["<BOS>"] and masked[0, 5] == c2i["N"] and masked[0, 6] == c2i["<EOS>"]
    assert np.all(masked[0, 1:5] == c2i["<MASK>"])


def test_cosine_decay_steps():
    assert core.compute_steps_per_epoch(5498, 32) == 171
    assert core.compute_steps_per_epoch(5498, 32) * 50 == 8550


def test_keras_parameter_counts_and_single_registration():
    tf = pytest.importorskip("tensorflow")
    ignored = [0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    for arch, expected in (("bilstm", 169841), ("lstm", 85233), ("gru", 65009)):
        model = core.build_sequence_model(arch, 32, 17, 32, 128, 0.2, 2e-3, 1e-4, 0.7, 0.1, 100, ignored)
        assert model.count_params() == expected
        tf.keras.backend.clear_session()


def test_prodigy_affinities_group_means():
    csv_path = REPO_ROOT / "data" / "docking" / "prodigy_affinities.csv"
    if not csv_path.exists():
        pytest.skip("data/docking/prodigy_affinities.csv not present")
    lines = [ln for ln in csv_path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    groups = {}
    for row in csv.DictReader(lines):
        groups.setdefault((row["partner"], row["regime"]), []).append(float(row["dG_kcal_per_mol"]))
    assert np.mean(groups[("ACE2 (6M0J)", "K-2/T-1.0")]) == pytest.approx(-11.625, abs=1e-3)
    assert np.mean(groups[("ACE2 (6M0J)", "K-4/T-1.7")]) == pytest.approx(-12.70, abs=1e-3)
    assert np.mean(groups[("CAB-A17 (8C0Y)", "K-2/T-1.0")]) == pytest.approx(-11.05, abs=1e-3)
    assert np.mean(groups[("CAB-A17 (8C0Y)", "K-4/T-1.7")]) == pytest.approx(-11.05, abs=1e-3)
