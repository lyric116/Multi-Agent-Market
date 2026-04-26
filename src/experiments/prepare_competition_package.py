from __future__ import annotations

import argparse
import json

from .package import build_competition_package


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the full competition delivery package")
    parser.add_argument(
        "--output-dir",
        default="outputs/competition_package",
        help="Directory for the generated package",
    )
    args = parser.parse_args()

    artifacts = build_competition_package(output_dir=args.output_dir)
    print(json.dumps(artifacts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
