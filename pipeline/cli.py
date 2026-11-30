"""Command-line interface for the experimental pipeline."""

import argparse
from collections.abc import Sequence
from pathlib import Path


DATASETS = ("metr-la", "pems-bay")
BACKBONE_METHODS = ("disp_fil", "nois_corr")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the supported experiment commands."""

    parser = argparse.ArgumentParser(
        description="Statistical graph backbones for traffic forecasting."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("forecast", "train and evaluate one frozen configuration"),
        ("sweep-backbones", "select one backbone parameter on validation data"),
        ("sweep-experiment", "run both methods on both datasets for one model"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--dry-run", action="store_true")
        command.add_argument("--quiet", action="store_true")
        if name == "sweep-experiment":
            command.add_argument("--resume", action="store_true")

    test = commands.add_parser(
        "test", help="summarize frozen final runs on the common test nodes"
    )
    test.add_argument("--protocol", type=Path, required=True)
    test.add_argument("--dry-run", action="store_true")

    build = commands.add_parser(
        "build-backbones", help="extract graph backbones for one or more datasets"
    )
    build.add_argument("--datasets", nargs="+", choices=DATASETS, required=True)
    build.add_argument("--method", choices=BACKBONE_METHODS, required=True)
    build.add_argument("--alpha", type=float, nargs="+")
    build.add_argument("--delta", type=float, nargs="+")
    build.add_argument("--overwrite", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "build-backbones":
        if args.method == "disp_fil" and (args.alpha is None or args.delta is not None):
            parser.error("disp_fil requires --alpha and does not accept --delta")
        if args.method == "nois_corr" and (args.delta is None or args.alpha is not None):
            parser.error("nois_corr requires --delta and does not accept --alpha")
    return args
