#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Four-method independent C-alpha RMSD verification (Biopython, Kabsch SVD, SciPy, TM-align)."""
from __future__ import annotations
import argparse, warnings
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
from scipy.spatial.transform import Rotation
warnings.filterwarnings("ignore")
from Bio.PDB import MMCIFParser, Superimposer
from Bio.PDB.Polypeptide import is_aa

AA3 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H",
       "ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V"}


def extract_ca(cif: Path, chain: str, span: Optional[Tuple[int, int]] = None):
    m = MMCIFParser(QUIET=True).get_structure("s", str(cif))[0][chain]
    return {r.id[1]: r for r in m if r.id[0] == " " and is_aa(r, standard=True) and "CA" in r
            and (span is None or span[0] <= r.id[1] <= span[1])}


def kabsch_rmsd(A: np.ndarray, B: np.ndarray) -> float:
    Ac, Bc = A - A.mean(0), B - B.mean(0)
    U, _, Vt = np.linalg.svd(Ac.T @ Bc)
    R = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    return float(np.sqrt((((R @ Ac.T).T - Bc) ** 2).sum(axis=1).mean()))


def scipy_rmsd(A: np.ndarray, B: np.ndarray) -> float:
    Ac, Bc = A - A.mean(0), B - B.mean(0)
    rot, _ = Rotation.align_vectors(Bc, Ac)
    return float(np.sqrt(((rot.apply(Ac) - Bc) ** 2).sum(axis=1).mean()))


def compare(label: str, pa: Path, ca: str, sa, pb: Path, cb: str, sb) -> None:
    A, B = extract_ca(pa, ca, sa), extract_ca(pb, cb, sb)
    shared = sorted(set(A) & set(B))
    if len(shared) < 4:
        print(f"{label:42s} n={len(shared):4d} | unresolved")
        return
    X = np.asarray([A[i]["CA"].coord for i in shared], dtype=np.float64)
    Y = np.asarray([B[i]["CA"].coord for i in shared], dtype=np.float64)
    sup = Superimposer()
    sup.set_atoms([B[i]["CA"] for i in shared], [A[i]["CA"] for i in shared])
    bp, kb, sp = float(sup.rms), kabsch_rmsd(X, Y), scipy_rmsd(X, Y)
    try:
        from tmtools import tm_align
        res = tm_align(X, Y, "".join(AA3.get(A[i].get_resname(), "X") for i in shared),
                       "".join(AA3.get(B[i].get_resname(), "X") for i in shared))
        tm_s = f"TM-align {res.rmsd:.3f} (TM={res.tm_norm_chain1:.3f})"
    except ImportError:
        tm_s = "TM-align n/a"
    print(f"{label:42s} n={len(shared):4d} | Biopython {bp:.3f} | Kabsch {kb:.3f} | SciPy {sp:.3f} | {tm_s}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Four-method C-alpha RMSD cross-check.")
    ap.add_argument("--af_dir", default="data/structures/alphafold_models")
    ap.add_argument("--pdb_dir", default="data/structures/deposited_pdb")
    args = ap.parse_args()
    af, pdb = Path(args.af_dir), Path(args.pdb_dir)
    compare("K-2/T-1.0 RBD vs 6M0J E", af / "k2.cif", "A", (330, 528), pdb / "6M0J.cif", "E", (330, 528))
    compare("K-4/T-1.7 RBD vs 6M0J E", af / "k4.cif", "A", (330, 528), pdb / "6M0J.cif", "E", (330, 528))
    for lab, lo, hi in (("NTD", 24, 293), ("RBD", 330, 528), ("SD1/SD2", 529, 685), ("S2", 686, 1273), ("Protomer", 1, 1273)):
        compare(f"K-2 {lab} vs 6VXX A", af / "k2.cif", "A", (lo, hi), pdb / "6VXX.cif", "A", (lo, hi))
        compare(f"K-4 {lab} vs 6VXX A", af / "k4.cif", "A", (lo, hi), pdb / "6VXX.cif", "A", (lo, hi))
    compare("8C0Y A vs 6M0J E (RBD)", pdb / "8C0Y.cif", "A", None, pdb / "6M0J.cif", "E", None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
