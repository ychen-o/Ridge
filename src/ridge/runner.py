from __future__ import annotations
import argparse
import yaml

from ridge.experiments.registry import EXPERIMENT_REGISTRY


def main():
    parser = argparse.ArgumentParser(description="Ridge experiment runner")
    parser.add_argument("--config", type=str, required=True, help="YAML config path")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    exp_cls = EXPERIMENT_REGISTRY[config["experiment"]["name"]]
    exp = exp_cls(config)

    run_logs = exp.run()

    print(f"Completed experiment: {len(run_logs)} runs.")


if __name__ == "__main__":
    main()
