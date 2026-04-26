from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import ExperimentConfig
from .runner import ExperimentRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a reproducible market simulation experiment")
    parser.add_argument("--config", required=True, help="Path to an experiment JSON config")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = ExperimentConfig.model_validate_json(config_path.read_text(encoding="utf-8"))
    result = ExperimentRunner(config).run()
    print(
        json.dumps(
            {
                "output_path": result["output_path"],
                "summary": result["summary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
