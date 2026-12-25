"""Command line: echo "text" | toolfence scan --source tool"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .guard import Guard, Policy

EXIT = {"allow": 0, "quarantine": 1, "block": 2}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="toolfence")
    sub = parser.add_subparsers(dest="cmd", required=True)
    scan = sub.add_parser("scan", help="scan a file or stdin; exit code 0 allow, 1 quarantine, 2 block")
    scan.add_argument("file", nargs="?", help="UTF-8 text file (default: stdin)")
    scan.add_argument("--source", choices=["tool", "user"], default="tool")
    scan.add_argument("--policy", help="JSON file with policy thresholds")
    args = parser.parse_args(argv)
    raw = Path(args.file).read_bytes() if args.file else sys.stdin.buffer.read()
    policy = Policy.from_json(args.policy) if args.policy else None
    verdict = Guard(policy).scan(raw.decode("utf-8", errors="replace"), args.source)
    print(json.dumps(verdict.to_dict()))
    return EXIT[verdict.action]


if __name__ == "__main__":
    raise SystemExit(main())
