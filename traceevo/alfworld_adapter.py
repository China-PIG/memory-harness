"""ALFWorld official TextWorld adapter; no expert wrapper, no admissible commands in prompts."""

import importlib.metadata
import re
import subprocess
from pathlib import Path

from .core import digest, filehash, publish, read

ALF_COMMIT = "aaba6870f86c5be6a08a491f32a50b906227bc3e"
TYPES = (
    "pick_and_place_simple",
    "look_at_obj_in_light",
    "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_two_obj_and_place",
)


def verify_install(source):
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if actual != ALF_COMMIT:
        raise ValueError("ALFWorld source commit mismatch")
    if subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip():
        raise ValueError("ALFWorld tracked source modified")
    import alfworld

    if not Path(alfworld.__file__).resolve().is_relative_to(Path(source).resolve()):
        raise ValueError("imported ALFWorld is not pinned checkout")
    return {
        "commit": actual,
        "alfworld": importlib.metadata.version("alfworld"),
        "textworld": importlib.metadata.version("textworld"),
    }


def inventory(data, split):
    if split not in ("train", "valid_seen"):
        raise ValueError("split prohibited")
    root = Path(data) / "json_2.1.1" / split
    if not root.is_dir():
        raise FileNotFoundError(root)
    rows = []
    excluded = {}

    def skip(reason):
        excluded[reason] = excluded.get(reason, 0) + 1

    for p in sorted(root.rglob("traj_data.json")):
        rel = p.parent.relative_to(root).as_posix()
        if "movable" in rel or "Sliced" in rel:
            skip("unsupported")
            continue
        # Only read metadata in the offline manifest process; never pass full trajectory to agent.
        typ = read(p)["task_type"]
        game = p.parent / "game.tw-pddl"
        if typ not in TYPES:
            skip("type")
            continue
        if not game.is_file():
            skip("missing_game")
            continue
        if read(game).get("solvable") is not True:
            skip("not_known_solvable")
            continue
        game_hash = filehash(game)
        rows.append(
            dict(
                task_id=f"alfworld:json_2.1.1:{split}:{rel}",
                split=split,
                task_type=typ,
                game_rel=game.relative_to(Path(data)).as_posix(),
                game_sha256=game_hash,
                metadata_sha256=filehash(p),
                case_fingerprint=game_hash,
            )
        )
    return rows, excluded


# Official json_2.1.1 metadata paired with the 0.4.2 games, in TYPES order.
FULL_SEEN_COUNTS = dict(zip(TYPES, (35, 13, 27, 16, 25, 24), strict=True))


def make_manifest(data, source, output, seed=42, eval_set="sample"):
    if eval_set not in ("sample", "full"):
        raise ValueError("unknown evaluation set")
    profile = verify_install(source)
    train, ex1 = inventory(data, "train")
    seen, ex2 = inventory(data, "valid_seen")
    counts = {
        s: {t: sum(x["task_type"] == t for x in rows) for t in TYPES}
        for s, rows in [("train", train), ("valid_seen", seen)]
    }
    if eval_set == "full" and counts["valid_seen"] != FULL_SEEN_COUNTS:
        raise ValueError(f"Full Valid Seen requires {FULL_SEEN_COUNTS}, found {counts['valid_seen']}")
    if any(counts["train"][t] < 12 or counts["valid_seen"][t] < 5 for t in TYPES):
        publish(
            Path(output).with_suffix(".insufficient.json"),
            dict(counts=counts, excluded={"train": ex1, "valid_seen": ex2}),
        )
        raise ValueError("insufficient eligible tasks, check dataset and split counts")
    # Deduplicate exact game bytes across groups and splits; do not silently substitute if insufficient.
    selected = {"smoke": [], "learn": [], "dev": []}
    used = set()
    for t in TYPES:
        dev_count = FULL_SEEN_COUNTS[t] if eval_set == "full" else 5
        for phase, rows, n in [("smoke", train, 2), ("learn", train, 10), ("dev", seen, dev_count)]:
            candidates = sorted(
                (x for x in rows if x["task_type"] == t), key=lambda x: digest([seed, phase, x["task_id"]])
            )
            group = []
            for x in candidates:
                if x["case_fingerprint"] in used:
                    continue
                used.add(x["case_fingerprint"])
                group.append(x)
                if len(group) == n:
                    break
            if len(group) != n:
                raise ValueError("insufficient nonoverlapping tasks")
            selected[phase].extend(group)
    for phase, rows in selected.items():
        rows.sort(key=lambda x: digest([seed, "order", phase, x["task_id"]]))
    dataset_revision = digest({"train": train, "valid_seen": seen})
    result = dict(
        schema_version="1",
        dataset="json_2.1.1",
        dataset_revision=dataset_revision,
        source_profile=profile,
        selection_seed=seed,
        eval_set=eval_set,
        counts=counts,
        excluded={"train": ex1, "valid_seen": ex2},
        groups=selected,
        inventory={"train": train, "valid_seen": seen},
    )
    publish(output, result)
    return result


def validate_manifest(m):
    eval_set = m.get("eval_set", "sample")
    if eval_set not in ("sample", "full"):
        raise ValueError("unknown evaluation set")
    if eval_set == "full" and len(m["inventory"]["valid_seen"]) != sum(FULL_SEEN_COUNTS.values()):
        raise ValueError("incomplete Valid Seen inventory")
    if m["source_profile"]["commit"] != ALF_COMMIT or m["dataset_revision"] != digest(m["inventory"]):
        raise ValueError("manifest revision mismatch")
    seen = set()
    ids = set()
    for phase, split, n in [("smoke", "train", 2), ("learn", "train", 10), ("dev", "valid_seen", 5)]:
        rows = m["groups"][phase]
        expected = FULL_SEEN_COUNTS if phase == "dev" and eval_set == "full" else dict.fromkeys(TYPES, n)
        if len(rows) != sum(expected.values()):
            raise ValueError("manifest count mismatch")
        for t in TYPES:
            if sum(x["task_type"] == t for x in rows) != expected[t]:
                raise ValueError("class count mismatch")
        for row in rows:
            if (
                row not in m["inventory"][split]
                or row["split"] != split
                or row["task_id"] in ids
                or row["case_fingerprint"] in seen
            ):
                raise ValueError("manifest overlap or unauthorized split")
            ids.add(row["task_id"])
            seen.add(row["case_fingerprint"])


class ALFWorldAdapter:
    def __init__(self, data, row, max_steps, seed):
        self.data = Path(data).resolve()
        self.row = row
        self.max_steps = max_steps
        self.seed = seed
        self.env = None

    def reset(self):
        import textworld
        import textworld.gym
        from alfworld.agents.environment.alfred_tw_env import (
            AlfredDemangler,
            AlfredInfos,
        )

        p = (self.data / self.row["game_rel"]).resolve()
        split_root = self.data / "json_2.1.1" / self.row["split"]
        if (
            self.row["split"] not in ("train", "valid_seen")
            or not p.is_relative_to(split_root)
            or filehash(p) != self.row["game_sha256"]
        ):
            raise ValueError("game file binding mismatch")
        if filehash(p.parent / "traj_data.json") != self.row["metadata_sha256"]:
            raise ValueError("metadata binding mismatch")
        # Official init_env wrapper stack, excluding expert entirely; single pinned game.
        infos = textworld.EnvInfos(won=True, extras=["gamefile"])
        env_id = textworld.gym.register_games(
            [str(p)],
            infos,
            batch_size=1,
            asynchronous=False,
            max_episode_steps=self.max_steps,
            wrappers=[AlfredDemangler(shuffle=False), AlfredInfos],
        )
        try:
            self.env = textworld.gym.make(env_id)
        finally:
            textworld.gym.registry.pop(env_id, None)
        if hasattr(self.env, "seed"):
            self.env.seed(self.seed)
            self.seed_applied = True
        else:
            self.seed_applied = False
        obs, info = self.env.reset()
        returned = Path(info["extra.gamefile"][0]).resolve()
        if returned != p:
            raise ValueError("environment loaded wrong game")
        observation = obs[0]
        match = re.search(r"Your task is to:\s*(.+)", observation, re.IGNORECASE)
        if not match:
            raise ValueError("cannot locate public task in reset observation")
        self.won = False
        self.done = False
        return match.group(1).strip(), observation

    def step(self, action):
        obs, _reward, done, info = self.env.step([action])
        if info["won"][0] is None:
            raise ValueError("missing environment score")
        self.won = bool(info["won"][0])
        self.done = bool(done[0]) or self.won
        return obs[0], self.done

    def score(self):
        return int(self.won)

    def close(self):
        if self.env is not None:
            self.env.close()
