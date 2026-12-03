#!/usr/bin/env python
"""Run the experiment stage by stage. Every stage saves its output and can be resumed.

    python run_pipeline.py all --out runs/main
    python run_pipeline.py generate --out runs/main --batch-size 32
"""

import argparse
from dataclasses import fields
from pathlib import Path

from watermark.config import CONDITIONS, SCHEMES, Config

STAGES = ["data", "generate", "attack", "evaluate", "plot", "verify"]
OVERRIDES = ["model", "n_calib", "n_test", "prompt_tokens", "gen_tokens", "human_tokens",
             "gamma", "delta", "seed"]


def load_config(run_dir, args):
    """A run directory keeps one config, so saved outputs never mix settings."""
    path = run_dir / "config.json"
    given = {k: getattr(args, k) for k in OVERRIDES if getattr(args, k) is not None}
    if path.exists():
        cfg = Config.load(path)
        clashes = {k: v for k, v in given.items() if getattr(cfg, k) != v}
        if clashes:
            raise SystemExit(f"{path} was created with different settings than {clashes}; "
                             "use a new --out directory")
        return cfg
    cfg = Config(**given)
    if cfg.human_tokens < cfg.gen_tokens:
        raise SystemExit("--human-tokens must be at least --gen-tokens")
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(path)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES + ["all"])
    parser.add_argument("--out", type=Path, default=Path("runs/main"))
    parser.add_argument("--batch-size", type=int, default=16, help="generation batch size")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    types = {f.name: f.type for f in fields(Config)}
    for name in OVERRIDES:
        parser.add_argument("--" + name.replace("_", "-"), type=types[name], default=None)
    args = parser.parse_args()
    cfg = load_config(args.out, args)
    schemes = [s for s in SCHEMES if s in args.conditions]

    # Imported per stage so that e.g. plotting does not load torch.
    for stage in STAGES if args.stage == "all" else [args.stage]:
        if stage == "data":
            from watermark.data import prepare_data
            prepare_data(cfg, args.out)
        elif stage == "generate":
            from watermark.generate import generate_all
            generate_all(cfg, args.out, args.batch_size, args.conditions)
        elif stage == "attack":
            from watermark.attacks import run_attacks
            run_attacks(cfg, args.out, schemes)
        elif stage == "evaluate":
            from watermark.evaluate import evaluate_all
            evaluate_all(cfg, args.out)
        elif stage == "plot":
            from watermark.plot import make_plots
            make_plots(cfg, args.out)
        elif stage == "verify":
            from watermark.verify import verify
            verify(cfg, args.out)


if __name__ == "__main__":
    main()
