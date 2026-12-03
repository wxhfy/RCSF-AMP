#!/usr/bin/env python3
"""Replace anonymous path placeholders in a final SUCF-AMP config."""

import os
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: materialize_config.py INPUT.yaml OUTPUT.yaml")

    data_root = os.environ.get("SUCF_DATA_ROOT")
    warm_start_root = os.environ.get("SUCF_WARM_START_ROOT")
    if not data_root or not warm_start_root:
        raise SystemExit("set SUCF_DATA_ROOT and SUCF_WARM_START_ROOT before materializing")

    source = Path(sys.argv[1]).read_text()
    rendered = source.replace("${SUCF_DATA_ROOT}", data_root.rstrip("/"))
    rendered = rendered.replace("${SUCF_WARM_START_ROOT}", warm_start_root.rstrip("/"))
    Path(sys.argv[2]).write_text(rendered)


if __name__ == "__main__":
    main()
