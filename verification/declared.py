#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify PDBePISA active-restraint contact satisfaction (<= 5.5 A) in top HADDOCK poses."""
from __future__ import annotations
import argparse, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
from Bio.PDB import NeighborSearch, PDBParser

FOLDERS = {"K-2/T-1.0 + ACE2": "RBd_k2_ace", "K-4/T-1.7 + ACE2": "BRD_k4_ace",
           "K-2/T-1.0 + antibody": "rbd_k2_ab", "K-4/T-1.7 + antibody": "rbd_k4_ab"}
AA3 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H",
       "ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V"}
EPI = [403,420,421,455,460,473,475,486,487,489,493,501,505]
RBDI = [417,446,449,453,455,456,486,487,493,498,500,501,502,505]
ACE2C = [24,30,31,35,37,38,41,42,82,83,353,393]
ABH, ABL = [31,32,33,52,54,56,58,100], [91,92]


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify HADDOCK active-restraint contact satisfaction.")
    ap.add_argument("--poses_dir", default="data/docking/poses")
    ap.add_argument("--cluster_map", default="data/docking/cluster_map.json")
    ap.add_argument("--output_json", default="runs/verification/declared_recovery.json")
    ap.add_argument("--cutoff", type=float, default=5.5)
    args = ap.parse_args()

    best = json.loads(Path(args.cluster_map).read_text(encoding="utf-8"))
    rows = []
    for sys_name, folder in FOLDERS.items():
        pose = best[f"{sys_name}|1"]
        m = PDBParser(QUIET=True).get_structure("x", str(Path(args.poses_dir) / folder / pose))[0]
        # Auto-detect RBD chain (residue span ~333-526) so A/B chain swaps are handled cleanly
        info = {}
        for ch in m:
            ids = sorted(r.id[1] for r in ch if r.id[0] == " " and r.get_resname() in AA3)
            if ids:
                info[ch.id] = (ids[0], ids[-1])
        rbd_id = min(info, key=lambda c: abs(info[c][0] - 333) + abs(info[c][1] - 526))
        oth_id = [c for c in info if c != rbd_id][0]
        rbd_ch, oth_ch = m[rbd_id], m[oth_id]

        atA = [a for a in rbd_ch.get_atoms() if a.element != "H"]
        atB = [b for b in oth_ch.get_atoms() if b.element != "H"]
        nsA, nsB = NeighborSearch(atA), NeighborSearch(atB)
        inA = {a.get_parent().id[1] for a in atA if nsB.search(a.coord, args.cutoff)}
        inB = {b.get_parent().id[1] for b in atB if nsA.search(b.coord, args.cutoff)}
        seqA = {r.id[1]: r.get_resname() for r in rbd_ch if r.id[0] == " "}
        seqB = {r.id[1]: r.get_resname() for r in oth_ch if r.id[0] == " "}
        groups = ([("RBD epitope", EPI, inA, seqA, 0), ("Ab heavy", ABH, inB, seqB, 199), ("Ab light", ABL, inB, seqB, 0)]
                  if "antibody" in sys_name else [("RBD ACE2-interface", RBDI, inA, seqA, 0), ("ACE2 contact face", ACE2C, inB, seqB, 0)])
        for gname, decl, inset, seq, off in groups:
            hit = [f"{AA3.get(seq.get(p+off, ''), '?')}{p}" for p in decl if (p + off) in inset]
            miss = [f"{AA3.get(seq.get(p+off, ''), '?')}{p}" for p in decl if (p + off) not in inset]
            rows.append({"system": sys_name, "pose": pose, "group": gname, "n": len(decl), "n_hit": len(hit), "hit": hit, "miss": miss})
            print(f"{sys_name:22s} | {gname:20s} | {len(hit):2d}/{len(decl):2d} | missed: {' '.join(miss) or 'none'}")

    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())