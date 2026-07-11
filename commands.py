from __future__ import annotations

import json
import sys

from convert import convert_manifest
from exceptions import ConversionError
from manifest import Manifest
from model_inspect import inspect_model
from runtime_tools import run_lms


def print_report(report) -> None:
    print(json.dumps(report.__dict__, indent=2, ensure_ascii=False))


def _handle_error(exc: ConversionError) -> int:
    print(f"Error: {exc}", file=sys.stderr)
    return 1


def cmd_inspect(manifest: Manifest, _args) -> int:
    try:
        print_report(inspect_model(manifest.source))
        return 0
    except ConversionError as exc:
        return _handle_error(exc)


def cmd_convert(manifest: Manifest, args) -> int:
    try:
        result = convert_manifest(manifest, force=args.force)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except ConversionError as exc:
        return _handle_error(exc)


def cmd_validate(manifest: Manifest, _args) -> int:
    try:
        result = run_lms(["load", manifest.lms_model_id])
        print(result.stdout, end="")
        print(result.stderr, end="", flush=True)
        return 0
    except ConversionError as exc:
        return _handle_error(exc)


def cmd_benchmark(manifest: Manifest, args) -> int:
    try:
        prompt = args.prompt or "Say hello in one sentence."
        result = run_lms(["chat", manifest.lms_model_id, "-p", prompt, "--stats", "-y"])
        print(result.stdout, end="")
        print(result.stderr, end="", flush=True)
        return 0
    except ConversionError as exc:
        return _handle_error(exc)
