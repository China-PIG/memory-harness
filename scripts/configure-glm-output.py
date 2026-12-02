"""Create a new GLM-5.3 client profile for bounded output validation retries."""

import argparse
from copy import deepcopy
import json
from pathlib import Path


def configure(original):
    config = deepcopy(original)
    if config["trajectory_judge"]["model"] != "glm-5.3":
        raise ValueError("This profile is specifically for GLM-5.3")
    config.setdefault("answer_judge", deepcopy(config["trajectory_judge"]))
    for role in ("trajectory_judge", "decision", "experience_writer", "answer_judge"):
        values = config[role]
        if values["model"] != "glm-5.3":
            continue
        values["max_tokens"] = 16384
        values["timeout"] = max(values.get("timeout", 300), 600)
        values.setdefault("request_options", {})["reasoning_effort"] = "low" if role == "answer_judge" else "high"
        if role in {"trajectory_judge", "answer_judge", "experience_writer"}:
            values["output_retry"] = dict(attempts=2, max_tokens=32768)
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    config = configure(json.loads(args.config.read_text()))
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    print("Created:", args.out)
    print("Validated-output roles: trajectory_judge, answer_judge, ExpeL experience_writer; attempts=2; budgets=16384/32768")


if __name__ == "__main__":
    main()
