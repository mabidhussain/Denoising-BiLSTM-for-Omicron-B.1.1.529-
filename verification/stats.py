#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Statistical verification of multi-run BiLSTM, LSTM, and GRU benchmarks.

Reads data/benchmarks/per_run_metrics.csv and computes
3-run means, sample SDs, two-sided Welch and paired t-tests, and audits for
incomplete runs.
"""
from __future__ import annotations
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def sample_mean(vals: List[float]) -> float:
    return sum(vals) / len(vals)


def sample_sd(vals: List[float]) -> float:
    m = sample_mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) >= 1e-300 else 1e-300)
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) >= 1e-300 else 1e-300)
            c = 1.0 + aa / c
            c = c if abs(c) >= 1e-300 else 1e-300
            delta = d * c
            h *= delta
        if abs(delta - 1.0) < 3e-16:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    return bt * _betacf(a, b, x) / a if x < (a + 1.0) / (a + b + 2.0) else 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t_val: float, df: float) -> float:
    x = df / (df + t_val * t_val)
    return 1.0 - 0.5 * _betai(df / 2.0, 0.5, x) if t_val > 0 else 0.5 * _betai(df / 2.0, 0.5, x)


def welch_t_test(a: List[float], b: List[float]) -> Tuple[float, float, float]:
    na, nb = len(a), len(b)
    va, vb = sample_sd(a) ** 2, sample_sd(b) ** 2
    se = math.sqrt(va / na + vb / nb)
    t_stat = (sample_mean(a) - sample_mean(b)) / se
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    return t_stat, df, 2.0 * (1.0 - student_t_cdf(abs(t_stat), df))


def paired_t_test(a: List[float], b: List[float]) -> Tuple[float, int, float, float]:
    diffs = [x - y for x, y in zip(a, b)]
    md = sample_mean(diffs)
    t_stat = md / (sample_sd(diffs) / math.sqrt(len(diffs)))
    df = len(diffs) - 1
    return t_stat, df, 2.0 * (1.0 - student_t_cdf(abs(t_stat), df)), md


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify multi-run benchmark statistics.")
    ap.add_argument("--metrics_csv", default="data/benchmarks/per_run_metrics.csv")
    ap.add_argument("--output_json", default=None)
    args = ap.parse_args()

    csv_path = Path(args.metrics_csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"Metrics CSV not found: {csv_path}")

    by_arch: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    warnings_list: List[str] = []

    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            arch, run_id, src = row["architecture"].strip(), row["run"].strip(), row.get("test_source", "").strip()
            disp = {}
            for split in ("train_accuracy", "validation_accuracy", "test_accuracy"):
                raw = (row.get(split) or "").strip()
                if raw:
                    v = float(raw)
                    by_arch[arch][split].append(v)
                    disp[split] = f"{v:.4f}"
                else:
                    disp[split] = "  --  "
                    if split == "test_accuracy":
                        warnings_list.append(f"{arch} Run {run_id}: missing ({src})")
            print(f"  {arch:7s} Run {run_id} | train {disp['train_accuracy']} | val {disp['validation_accuracy']} | test {disp['test_accuracy']} ({src})")

    print("\n=== Summary (Mean +/- Sample SD) ===")
    summary: Dict[str, dict] = {}
    for arch in ("BiLSTM", "LSTM", "GRU"):
        summary[arch] = {}
        for split in ("train_accuracy", "validation_accuracy", "test_accuracy"):
            vals = by_arch[arch][split]
            if len(vals) >= 2:
                m, s = sample_mean(vals), sample_sd(vals)
                summary[arch][split] = {"n": len(vals), "mean": round(m, 6), "sd": round(s, 6)}
                print(f"  {arch:7s} {split:20s}: n={len(vals)} | {m:.4f} +/- {s:.4f}")

    print("\n=== Two-Sided Tests (Held-Out Test Accuracy) ===")
    b_test = by_arch["BiLSTM"]["test_accuracy"]
    tests_out: Dict[str, dict] = {}
    for base in ("GRU", "LSTM"):
        o_test = by_arch[base]["test_accuracy"]
        if len(b_test) >= 2 and len(o_test) >= 2:
            tw, dfw, pw = welch_t_test(b_test, o_test)
            print(f"  Welch  BiLSTM vs {base:4s}: t={tw:.3f}, df={dfw:.2f}, p={pw:.4f}")
            tests_out[f"welch_vs_{base.lower()}"] = {"t": round(tw, 4), "df": round(dfw, 3), "p": round(pw, 6)}
            if len(b_test) == len(o_test):
                tp, dfp, pp, md = paired_t_test(b_test, o_test)
                print(f"  Paired BiLSTM vs {base:4s}: diff={md:+.5f}, t={tp:.3f}, df={dfp}, p={pp:.4f}")
                tests_out[f"paired_vs_{base.lower()}"] = {"diff": round(md, 6), "t": round(tp, 4), "df": dfp, "p": round(pp, 6)}

    if warnings_list:
        print("\n[AUDIT WARNING] Incomplete runs:")
        for w in warnings_list:
            print(f"  - {w}")
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": summary, "tests": tests_out, "warnings": warnings_list}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
