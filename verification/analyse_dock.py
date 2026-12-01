#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify PRODIGY 6-class heavy-atom contacts (<= 5.5 A) across all 16 HADDOCK 2.4 poses."""
from __future__ import annotations
import argparse, csv, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
from Bio.PDB import NeighborSearch, PDBParser

RES_CLASS = {
    **{r: "apolar" for r in ("ALA","CYS","GLY","PHE","ILE","MET","LEU","PRO","TRP","VAL","TYR")},
    **{r: "polar" for r in ("ASN","GLN","SER","THR")},
    **{r: "charged" for r in ("ASP","GLU","HIS","LYS","ARG")},
}
ORDER = [("charged","charged"),("charged","polar"),("charged","apolar"),("polar","polar"),("polar","apolar"),("apolar","apolar")]
FOLDERS = {"K-2/T-1.0 + ACE2": "RBd_k2_ace", "K-4/T-1.7 + ACE2": "BRD_k4_ace",
           "K-2/T-1.0 + antibody": "rbd_k2_ab", "K-4/T-1.7 + antibody": "rbd_k4_ab"}


def compute_pose(pdb: Path, cutoff: float = 5.5) -> dict:
    st = PDBParser(QUIET=True).get_structure("x", str(pdb))[0]
    info = {}
    for ch in st:
        aa = [r for r in ch if r.id[0] == " " and r.get_resname() in RES_CLASS]
        nag = sum(1 for r in ch if r.get_resname() == "NAG")
        if aa:
            ids = sorted(r.id[1] for r in aa)
            info[ch.id] = {"lo": ids[0], "hi": ids[-1], "nag": nag, "res": aa}
    rbd = min(info, key=lambda c: abs(info[c]["lo"] - 333) + abs(info[c]["hi"] - 526))
    oth = [c for c in info if c != rbd][0]
    A = [a for r in info[rbd]["res"] for a in r if a.element != "H"]
    B = [a for r in info[oth]["res"] for a in r if a.element != "H"]
    ns = NeighborSearch(B)
    pairs = {(a.get_parent().id[1], a.get_parent().get_resname(), b.get_parent().id[1], b.get_parent().get_resname())
             for a in A for b in ns.search(a.coord, cutoff)}
    rk = {"charged": 0, "polar": 1, "apolar": 2}
    cnt = {k: 0 for k in ORDER}
    for _, n1, _, n2 in pairs:
        cnt[tuple(sorted((RES_CLASS[n1], RES_CLASS[n2]), key=lambda z: rk[z]))] += 1
    return {"total_ic": len(pairs), "rbd_nag": info[rbd]["nag"], "partner_nag": info[oth]["nag"],
            "vec": [cnt[k] for k in ORDER], "counts": {f"{a}-{b}": cnt[(a, b)] for a, b in ORDER}}


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify PRODIGY 6-class contacts across HADDOCK poses.")
    ap.add_argument("--poses_dir", default="data/docking/poses")
    ap.add_argument("--cluster_map", default="data/docking/cluster_map.json")
    ap.add_argument("--expected_json", default="data/docking/prodigy_expected_contacts.json")
    ap.add_argument("--output_dir", default="runs/verification")
    ap.add_argument("--cutoff", type=float, default=5.5)
    args = ap.parse_args()

    cmap = json.loads(Path(args.cluster_map).read_text(encoding="utf-8"))
    exp = json.loads(Path(args.expected_json).read_text(encoding="utf-8")) if Path(args.expected_json).exists() else {}
    rows, mismatches = [], 0
    for key, pose in cmap.items():
        sys_name, rank = key.split("|")
        res = compute_pose(Path(args.poses_dir) / FOLDERS[sys_name] / pose, args.cutoff)
        ok = (res["vec"] == exp.get(key)) if key in exp else None
        if ok is False:
            mismatches += 1
        rows.append({"system": sys_name, "rank": rank, "pose": pose, "total_ic": res["total_ic"],
                     "rbd_nag": res["rbd_nag"], "partner_nag": res["partner_nag"], **res["counts"], "matches_prodigy": ok})
        print(f"{sys_name:22s} #{rank} ({pose:14s}) | ICs={res['total_ic']:2d} | vec={res['vec']} | match={ok}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "dock_contacts.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
