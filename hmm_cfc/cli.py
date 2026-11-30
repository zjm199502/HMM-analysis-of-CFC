"""Command line entry point: ``hmm-cfc analyze <file> [options]``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .io import load_groups, load_motion_index, random_groups
from .model import ModelConfig
from .pipeline import AnalysisConfig, export_results, run_analysis
from .preprocess import PreprocessConfig
from .protocol import load_protocol


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hmm-cfc",
                                description="HMM analysis of fear-conditioning motion index data")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", help="run the analysis on one motion index file")
    a.add_argument("file", type=Path, help=".xlsx / .csv file, one column per animal")
    a.add_argument("-o", "--out", type=Path, help="output folder (default: <file>_results)")
    a.add_argument("--sheet", default=0, help="Excel sheet name or index (default: first)")
    a.add_argument("--fps", type=float, default=30.0, help="video frame rate (default 30)")
    a.add_argument("--bin", type=float, default=1.0, dest="bin_s", help="bin width in s (default 1)")
    a.add_argument("--start", type=float, default=0.0, help="analysis start time in s")
    a.add_argument("--end", type=float, default=None, help="analysis end time in s")
    a.add_argument("--transform", choices=["log1p", "sqrt", "none"], default="log1p")
    a.add_argument("--kmin", type=int, default=2)
    a.add_argument("--kmax", type=int, default=8)
    a.add_argument("--k", type=int, default=4, help="number of states (default 4)")
    a.add_argument("--auto-k", action="store_true",
                   help="choose the number of states without supervision (kmin..kmax, --criterion)")
    a.add_argument("--criterion", choices=["bic_elbow", "bic", "aic"], default="bic_elbow")
    a.add_argument("--restarts", type=int, default=10, help="random restarts per K")
    a.add_argument("--seed", type=int, default=0)
    g = a.add_mutually_exclusive_group()
    g.add_argument("--groups", type=Path, help="CSV/Excel with columns: animal, group")
    g.add_argument("--random-groups", type=int, metavar="N",
                   help="randomly split animals into N groups (for validation)")
    a.add_argument("--windows", type=Path,
                   help="protocol / window table (name, start s, end s): metrics per window")
    a.add_argument("--no-figures", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    sheet = int(args.sheet) if str(args.sheet).isdigit() else args.sheet
    df = load_motion_index(args.file, sheet=sheet)
    print(f"Loaded {df.shape[1]} animals x {df.shape[0]} frames from {args.file.name}")

    if args.groups:
        groups = load_groups(args.groups)
    elif args.random_groups:
        groups = random_groups(df.columns, args.random_groups, seed=args.seed)
    else:
        groups = {}

    cfg = AnalysisConfig(
        pre=PreprocessConfig(fps=args.fps, bin_s=args.bin_s, transform=args.transform,
                             start_s=args.start, end_s=args.end, seed=args.seed),
        model=ModelConfig(k_min=args.kmin, k_max=args.kmax, n_restarts=args.restarts,
                          criterion=args.criterion, seed=args.seed),
        fixed_k=None if args.auto_k else args.k,
        windows=load_protocol(args.windows) if args.windows else [],
    )

    def progress(k, done, total):
        if k is not None:
            print(f"  fitting K={k} ({done + 1}/{total})", flush=True)

    res = run_analysis(df, cfg, groups, progress=progress)
    print(f"{'Selected' if args.auto_k else 'Using'} K = {res.n_states}: {', '.join(res.names)}")
    out = args.out or args.file.with_name(args.file.stem + "_results")
    export_results(res, out, source=str(args.file.name), figures=not args.no_figures)
    print(f"Results written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
