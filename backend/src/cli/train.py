from __future__ import annotations

import argparse
import json

from backend.src.change_detection.config import load_yaml
from backend.src.change_detection.models import dinov2_siamese  # noqa: F401
from backend.src.change_detection.engine.trainer import train_from_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    result = train_from_config(load_yaml(args.config))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
