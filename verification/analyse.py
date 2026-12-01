#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify substitutions, domain shares, 22 N-X-S/T sequons, and Biopython C-alpha RMSD."""
from __future__ import annotations
import argparse, json, re, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
from Bio import SeqIO
from Bio.PDB import MMCIFParser, Superimposer
from Bio.PDB.Polypeptide import index_to_one, three_to_index

SPIKE_DOMAINS = [
    ("Signal peptide", 1, 13), ("N-terminal domain", 24, 293),
    ("Receptor-binding domain", 330, 528), ("SD1 / SD2 and furin region", 529, 685),
    ("S2 subunit", 686, 1273),
]


def domain_of(pos: int) -> str:
    for name, lo, hi in SPIKE_DOMAINS:
        if lo <= pos <= hi:
            return name
    return "linker"


def calc_rmsd(fixed, moving) -> float:
    sup = Superimposer()
    sup.set_atoms(fixed, moving)
    return float(sup.rms)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify variant substitutions, sequons, and C-alpha RMSD.")
    ap.add_argument("--ref_fasta", default="data/reference/P0DTC2.fasta")
    ap.add_argument("--af_dir", default="data/structures/alphafold_models")
    ap.add_argument("--pdb_dir", default="data/structures/deposited_pdb")
    ap.add_argument("--output_json", default="runs/verification/analysis.json")
    args = ap.parse_args()

    ref_seq = str(next(SeqIO.parse(str(Path(args.ref_fasta)), "fasta")).seq)
    parser = MMCIFParser(QUIET=True)
    af_dir, pdb_dir = Path(args.af_dir), Path(args.pdb_dir)

    models = {}
    for tag, fname in (("K-2/T-1.0", "k2.cif"), ("K-4/T-1.7", "k4.cif")):
        ch = next(iter(parser.get_structure(tag, str(af_dir / fname))[0]))
        res = {r.id[1]: r for r in ch if r.id[0] == " "}
        seq = "".join(index_to_one(three_to_index(res[i].get_resname())) for i in sorted(res))
        models[tag] = {"res": res, "seq": seq, "plddt": {i: float(res[i]["CA"].get_bfactor()) for i in res if "CA" in res[i]}}

    subs = {}
    for tag, m in models.items():
        diff = [(i + 1, ref_seq[i], m["seq"][i]) for i in range(min(len(ref_seq), len(m["seq"]))) if ref_seq[i] != m["seq"][i]]
        subs[tag] = diff
        print(f"\n{tag}: {len(diff)} substitutions vs Wuhan-Hu-1")
        for pos, wt, mut in diff:
            print(f"  {wt}{pos}{mut:4s} | {domain_of(pos):28s} | pLDDT={m['plddt'].get(pos, float('nan')):.1f}")

    ref_seqn = [m.start() + 1 for m in re.finditer(r"(?=N[^P][ST])", ref_seq)]
    print(f"\nReference N-X-S/T sequons ({len(ref_seqn)}): {ref_seqn}")
    for tag, m in models.items():
        s2 = [x.start() + 1 for x in re.finditer(r"(?=N[^P][ST])", m["seq"])]
        print(f"  {tag}: {len(s2)} sequons | lost={sorted(set(ref_seqn)-set(s2))} | gained={sorted(set(s2)-set(ref_seqn))}")

    rbd_ref = {r.id[1]: r for r in parser.get_structure("6M0J", str(pdb_dir / "6M0J.cif"))[0]["E"] if r.id[0] == " "}
    spk_ref = {r.id[1]: r for r in parser.get_structure("6VXX", str(pdb_dir / "6VXX.cif"))[0]["A"] if r.id[0] == " "}
    res_rmsd = {}
    for tag, m in models.items():
        c6 = [i for i in sorted(set(rbd_ref) & set(m["res"])) if "CA" in rbd_ref[i] and "CA" in m["res"][i]]
        r6 = calc_rmsd([rbd_ref[i]["CA"] for i in c6], [m["res"][i]["CA"] for i in c6])
        res_rmsd[tag] = {"RBD vs 6M0J": [round(r6, 3), len(c6)]}
        print(f"{tag:10s} RBD vs 6M0J: {r6:.2f} A ({len(c6)} Ca)")
        for name, lo, hi in SPIKE_DOMAINS + [("Whole protomer", 1, 1273)]:
            cv = [i for i in sorted(set(spk_ref) & set(m["res"])) if lo <= i <= hi and "CA" in spk_ref[i] and "CA" in m["res"][i]]
            if len(cv) >= 10:
                rv = calc_rmsd([spk_ref[i]["CA"] for i in cv], [m["res"][i]["CA"] for i in cv])
                res_rmsd[tag][name] = [round(rv, 3), len(cv)]
                print(f"{tag:10s} {name:28s} vs 6VXX: {rv:.2f} A ({len(cv)} Ca)")

    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rmsd": res_rmsd, "subs": {k: [[p, a, b, domain_of(p)] for p, a, b in v] for k, v in subs.items()}, "sequons": ref_seqn}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
