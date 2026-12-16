"""Command-line analysis: ``python -m deepfake_detector path/to/file [--out DIR]`` prints the JSON report."""

from __future__ import annotations

import argparse
import logging
import sys
import uuid
from pathlib import Path

from deepfake_detector.media import MediaError
from deepfake_detector.pipeline import Pipeline


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="deepfake_detector", description="Score an image, video or audio file for manipulation."
    )
    ap.add_argument("file", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="directory for evidence images (default: var/cli/<id>)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    analysis_id = uuid.uuid4().hex
    out = args.out or Path("var/cli") / analysis_id
    try:
        report = Pipeline().analyze(args.file, analysis_id, args.file.name, out, out.as_posix())
    except MediaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
