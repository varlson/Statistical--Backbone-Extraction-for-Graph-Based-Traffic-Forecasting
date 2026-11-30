"""Entry point for the experimental pipeline."""

import sys
from collections.abc import Sequence

from pipeline.test_final import summarize_test_protocol
from pipeline.build_backbones import build_backbones
from pipeline.cli import parse_args
from pipeline.config import load_forecast_config, load_sweep_config, load_sweep_experiment_config
from pipeline.experiment_use_cases.sweep import run_sweep_experiment
from pipeline.run_forecast import run_forecast_config
from pipeline.sweep import run_sweep_config


def main(argv: Sequence[str] | None = None) -> int:
    """Run one supported command and report expected input errors cleanly."""

    args = parse_args(argv)
    try:
        if args.command == "forecast":
            run_forecast_config(load_forecast_config(args.config), dry_run=args.dry_run, progress=not args.quiet)
        elif args.command == "sweep-backbones":
            run_sweep_config(load_sweep_config(args.config), dry_run=args.dry_run, progress=not args.quiet)
        elif args.command == "sweep-experiment":
            run_sweep_experiment(load_sweep_experiment_config(args.config), dry_run=args.dry_run, progress=not args.quiet, resume=args.resume)
        elif args.command == "test":
            summarize_test_protocol(args.protocol, dry_run=args.dry_run)
        elif args.command == "build-backbones":
            build_backbones(args.datasets, args.method, alpha=args.alpha, delta=args.delta, overwrite=args.overwrite)
    except (FileExistsError, FileNotFoundError, FloatingPointError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
