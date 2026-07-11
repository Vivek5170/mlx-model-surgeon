from __future__ import annotations

import argparse
import sys
from pathlib import Path

from commands import cmd_benchmark, cmd_convert, cmd_inspect, cmd_validate
from manifest import Manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="toolkit.py")
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("inspect", "convert", "validate", "benchmark"):
        p = sub.add_parser(name)
        p.add_argument("manifest", type=Path)
        if name == "convert":
            p.add_argument("--force", action="store_true")
        if name == "benchmark":
            p.add_argument("--prompt", type=str)
        p.set_defaults(func={
            "inspect": cmd_inspect,
            "convert": cmd_convert,
            "validate": cmd_validate,
            "benchmark": cmd_benchmark,
        }[name])

    return parser


def main(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv[1:])
    manifest = Manifest.load(args.manifest)
    return args.func(manifest, args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
