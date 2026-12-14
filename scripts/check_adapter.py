"""Real, no-model environment reset/read-only-look preflight on first smoke task."""

import argparse
import json
from pathlib import Path

from traceevo.alfworld_adapter import ALFWorldAdapter, validate_manifest, verify_install
from traceevo.core import digest, publish, read


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--alfworld-source", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    m = read(args.manifest)
    validate_manifest(m)
    profile = verify_install(args.alfworld_source)
    if profile != m["source_profile"]:
        raise ValueError("environment profile mismatch")
    row = m["groups"]["smoke"][0]
    initial = []
    results = []
    for _ in range(2):
        env = ALFWorldAdapter(args.data, row, 20, args.seed)
        try:
            desc, obs = env.reset()
            initial.append(digest([desc, obs]))
            o, done = env.step("look")
            results.append(
                {"observation": o, "done": done, "score": env.score(), "seed_applied": env.seed_applied}
            )
        finally:
            env.close()
    result = {
        "task_id": row["task_id"],
        "initial_hashes": initial,
        "look_results": results,
        "match": initial[0] == initial[1],
        "api_calls": 0,
        "profile": profile,
    }
    publish(Path(args.output), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(not result["match"])


if __name__ == "__main__":
    main()
