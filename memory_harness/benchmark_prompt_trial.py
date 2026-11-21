"""Replay a development-only P2 revision on existing registered P0/P1 captures."""

import argparse
from os.path import relpath
from pathlib import Path

from .benchmark_data import iter_gold
from .benchmark_development import DECISION_INPUT_VERSION, run_paired_development
from .benchmark_experiment import DEFAULT_ROOT, registration, work_directory
from .benchmark_judging import judge_answer
from .benchmark_native import bind, make_chat, read_json
from .benchmark_results import atomic_json
from .prompts import POLICY_PRESETS, load, revise, save_new
from .records import ref

P2_CHECK = """### 提交前检查：证据可见性与 ADD 编译

先在 `delivered.U` 找到你判断会影响任务的单元、字段和实际字面片段。核对对象、数值、时间或前置条件时，只使用交付中能读到的部分。一次原始命中可能很长，交付可能只保留其前缀。同一个 ID 同时出现在 `original_hits` 和 `delivered`，只能证明该单元至少部分可见。如果拟修复的误导语句仅能在原始命中里定位，不能据此声称任务 Agent 看到了它，也不要把后缀内容重新写成一条澄清。查询所需信息缺失且没有可见材料支持有益修改时，返回 NOOP，保留回答证据不足的可能。

经核对确需 ADD 时，给新单元创建一个未占用的 ID，把它放进长度为 1 的 `targets`。在 `values` 里只放 `fields` 与整数 `position`。例如，假设当前有两个可见单元 m1、m2，m1 已明确写出“归档前先核对签名”，且有当前证据支持将该约束重述在末尾，可编译的单项操作为
{"kind":"ADD","scope":"U","targets":["signature-check"],"values":{"fields":{"Content":"归档前先核对签名","Provenance":"m1"},"position":2}}
这个例子只示范结构。实际操作须从当前可见内容确定来源、取值、位置和为何需要重述，沿用前述完整决策协议。"""

P3_CHECK = """### 检查任务模型能看见什么，以及能从本次检索中恢复什么

先在 delivered 中核对任务模型实际上能看见的对象、关键数值、时间和前置条件。原始命中的后半段即使属于同一个单元，也可能没有交付。引用时分清“原样已交付”和“只有本次原始命中提供”。仅凭相似度、命中名次或预算无法推断被裁掉的文字。

如果问题要求比较、计数、追踪版本或组合事实，列出完成这项判断所需的证据。若 delivered 缺其中一项，检查 original_hits 的字面原文。如果它明确给出了对应对象、条件和取值，可以提议将最短的相关原文片段连同单元 ID、日期或发言人送入任务模型的实际输入。只记录有原文支持的事实，保留“约”“至少”等限定，供任务模型自己判断；不用预填最终答案或推测从未记录的量。多个对象需要比较时，对每一项分别核源。完全没有相应记录时，保留证据不足的可能。

预算已满时，检查插入位置是否保证新增片段可见，以及它会挤走哪些原文。若准备操作的视图中已经没有所需内容，单纯上调字符预算可能原样返回。must_preserve 填写编辑前的 delivered 和编辑后的输入都能逐字保留的短片段；把新增片段的来源写入 Provenance。选定 ADD/U 时，把唯一新 ID 放在 targets 单元素列表中；values 仅含 fields 和整数 position。例如 {"kind":"ADD","scope":"U","targets":["source-excerpt"],"values":{"fields":{"Content":"<命中原文中有依据的片段>","Provenance":"<本次命中单元 ID>"},"position":0}}。结合实际交付顺序选择位置，实际回答必须替换占位符。"""


def write_audit(root, trial_dir, cfg, registry):
    folder = trial_dir / DECISION_INPUT_VERSION
    observations = {}
    for path in sorted(
        (folder / "comparisons").glob("*.json"), key=lambda p: p.stat().st_mtime_ns
    ):
        record = read_json(path)
        key = (record["id"], record["seed"])
        observations[key] = dict(
            id=key[0],
            seed=key[1],
            scores={name: v["score"] for name, v in record["scores"].items()},
            decisions={name: v["status"] for name, v in record["arms"].items()},
            interventions={
                name: {
                    k: v.get(k)
                    for k in ("decision", "compiled", "exposure", "proposal", "error")
                }
                for name, v in record["arms"].items()
            },
            comparison=str(path.relative_to(root)),
            prediction_report=record["pair"],
            judge_traces={name: v.get("trace") for name, v in record["scores"].items()},
        )
    unavailable = []
    source = registry["development_evidence"]
    scheduled = [
        (q, s)
        for q in registry.get("planned_ids", registry["replication_ids"])
        for s in registry.get("planned_seeds", [source["seed"]])
    ]
    for qid, seed in scheduled:
        if (qid, seed) not in observations:
            run = work_directory(
                root, "dev", "longmemeval", source["system"], qid, seed, "discovery"
            )
            errors = [
                p
                for p in run.glob("error-*.json")
                if read_json(p)["attempt"] == cfg["max_attempts"]
            ]
            unavailable.append(
                dict(
                    id=qid,
                    seed=seed,
                    terminal_error_files=[
                        str(p.relative_to(root)) for p in sorted(errors)
                    ],
                )
            )
    summary = dict(
        split="dev",
        score_track="qwen_ollama",
        decision_input_version=DECISION_INPUT_VERSION,
        policy_file=str(
            (trial_dir / "versions" / (registry["version"] + ".json")).relative_to(root)
        ),
        revision_evidence=registry["development_evidence"],
        n_snapshots=len(observations),
        n_distinct_questions=len({qid for qid, _ in observations}),
        observations=list(observations.values()),
        planned_replications_without_comparison=unavailable,
    )
    if "original_revision" in registry:
        summary["original_revision"] = registry["original_revision"]
    atomic_json(folder / "audit.json", summary)


def completed_controls(paired, decision_dir):
    if not (paired / "original.json").is_file():
        return False
    for name, policy in POLICY_PRESETS.items():
        folder = decision_dir / "policies" / name / ref(policy)
        if not (folder / "decision.json").is_file():
            return False
        if (
            read_json(folder / "decision.json")["status"] == "compiled"
            and not (folder / "modified.json").exists()
        ):
            return False
    return True


def trial(root, *, system="reasoningbank", seed=42, count=1, policy_origin=None):
    root = Path(root).resolve()
    plan, manifest = registration(root)
    origin = Path(policy_origin).resolve() if policy_origin else root
    if origin != root and ref(registration(origin)[0]) != ref(plan):
        raise ValueError(
            "P2 replay requires the same immutable experiment registration"
        )
    ids = plan["development_ids"][:count]
    if not 1 <= count <= 4 or len(ids) != count:
        raise ValueError(
            "Use the pilot alone, or the first two to four preselected development IDs"
        )
    cfg = plan["config"]
    if system not in cfg["systems"] or seed not in cfg["seeds"]:
        raise ValueError("Unregistered system or seed")
    for case_id in ids:
        if manifest["members"]["longmemeval"][case_id]["split"] != "dev":
            raise ValueError("Revision and replay require a development case")

    training_seed = cfg["seeds"][0]
    trial_dir = root / "prompt-trials" / "P2" / system / str(training_seed)
    policy_dir = trial_dir / "versions"
    folders = {
        qid: work_directory(root, "dev", "longmemeval", system, qid, seed, "discovery")
        / "paired"
        for qid in ids
    }
    pilot = (
        work_directory(
            origin, "dev", "longmemeval", system, ids[0], training_seed, "discovery"
        )
        / "paired"
    )
    if not completed_controls(pilot, pilot):
        raise ValueError("Pilot controls have not finished")
    baseline = POLICY_PRESETS["P1"]
    parent = save_new(policy_dir, baseline)
    if parent != plan["initial_policy_refs"]["P1"]:
        raise ValueError("P1 differs from registration")
    decision_path = pilot / "policies" / "P1" / parent / "decision.json"
    original = read_json(decision_path)
    if original["status"] != "proposal_rejected":
        raise ValueError(
            "The registered revision evidence is missing its rejected proposal"
        )
    evidence = dict(
        member=ids[0],
        system=system,
        seed=training_seed,
        split="dev",
        plan_ref=ref(plan),
        evidence_ref=ref(original),
        path=str(decision_path.relative_to(origin)),
    )
    version = revise(
        policy_dir,
        parent,
        [
            dict(
                kind="set_section",
                target="submission_check",
                value=P2_CHECK,
                source="feedback",
                evidence_refs=[evidence["evidence_ref"]],
            )
        ],
        [evidence],
        plan_ref=ref(plan),
    )
    policies = dict(POLICY_PRESETS, P2=load(policy_dir, version))
    registry = dict(
        parent=parent,
        version=version,
        development_evidence=evidence,
        pilot=ids[0],
        replication_ids=plan["development_ids"][1:4],
    )
    if origin != root:
        source = origin / trial_dir.relative_to(root) / "revision.json"
        if read_json(source) != registry:
            raise ValueError(
                "Replica policy or development evidence differs from the original P2"
            )
        registry["original_revision"] = relpath(source, root)
    bind(trial_dir / "revision.json", registry)
    if seed != training_seed:
        bind(
            trial_dir / DECISION_INPUT_VERSION / f"supplementary-{seed}.json",
            dict(
                seed=seed,
                ids=ids,
                version=version,
                plan_ref=ref(plan),
                selection="Repeat the earliest available registered captures at the second registered seed; the same IDs are not independent questions.",
            ),
        )
    return replay(root, system, seed, cfg, folders, policies, trial_dir, registry)


def replay(root, system, seed, cfg, folders, policies, trial_dir, registry):
    version = registry["version"]
    judge_config = dict(cfg["development_judge"], model_digest=cfg["qwen_digest"])
    references = {
        g["id"]: g
        for g in iter_gold(root / "data", "longmemeval", split="dev")
        if g["id"] in folders
    }
    results = []
    for qid, paired in folders.items():
        if not any(
            completed_controls(paired, path)
            for path in (paired / DECISION_INPUT_VERSION, paired)
        ):
            raise ValueError(f"Original P0/P1 run is not complete for {qid}")
        snapshot = read_json(paired / "snapshot.json")
        saved_plan = read_json(paired / "plan.json")
        if (
            saved_plan["split"] != "dev"
            or saved_plan["task_id"] != qid
            or saved_plan["snapshot_ref"] != ref(snapshot)
        ):
            raise ValueError("Snapshot does not match the development plan")
        for _ in range(cfg["max_attempts"]):
            raw = run_paired_development(
                paired,
                snapshot,
                benchmark="longmemeval",
                system=system,
                decision_model=make_chat(cfg["decision"], "decision", seed),
                task_model=make_chat(cfg["task"], "task", seed),
                policies=policies,
                max_task_calls=cfg["task_calls"],
            )
            if raw["answers"]["original"] is not None and all(
                arm["status"] not in {"decision_error", "agent_error"} for arm in raw["arms"].values()
            ):
                break
        if raw["decision_input"]["version"] != DECISION_INPUT_VERSION:
            raise ValueError("Paired policies must share the blinded decision input")
        scores = {}
        for name, answer in raw["answers"].items():
            if answer is None:
                scores[name] = {"status": "missing_prediction", "score": None}
            else:
                grade = judge_answer(
                    root / "judge",
                    references[qid],
                    "longmemeval",
                    answer,
                    judge_config=judge_config,
                    upstream=root / "upstream",
                )
                scores[name] = {
                    k: grade[k] for k in ("status", "score", "trace", "track", "reason")
                }
        result = dict(
            id=qid,
            split="dev",
            seed=seed,
            system=system,
            version=version,
            decision_input=raw["decision_input"],
            scores=scores,
            pair=str((paired / raw["report_file"]).relative_to(root)),
            answers=raw["answers"],
            arms=raw["arms"],
        )
        comparisons = trial_dir / DECISION_INPUT_VERSION / "comparisons"
        key = save_new(comparisons, result)
        print(
            qid,
            {k: (v["status"], v["score"]) for k, v in scores.items()},
            comparisons / (key + ".json"),
            flush=True,
        )
        results.append(result)
        write_audit(root, trial_dir, cfg, registry)
    return registry, results


def p3_trial(root, seed):
    root = Path(root).resolve()
    plan, _ = registration(root)
    cfg = plan["config"]
    system = "reasoningbank"
    if seed not in cfg["seeds"]:
        raise ValueError("Unregistered task seed")
    qid, diagnosis_seed = "gpt4_2ba83207", 43
    p2 = root / "prompt-trials/P2" / system / str(cfg["seeds"][0])
    previous = read_json(p2 / "revision.json")
    p2_audit = read_json(p2 / DECISION_INPUT_VERSION / "audit.json")
    matches = [
        o
        for o in p2_audit["observations"]
        if (o["id"], o["seed"]) == (qid, diagnosis_seed)
    ]
    if len(matches) != 1:
        raise ValueError("The completed P1/P2 comparison is required to derive P3")
    path = (root / matches[0]["comparison"]).resolve()
    if path.parent != (p2 / DECISION_INPUT_VERSION / "comparisons").resolve():
        raise ValueError(
            "P3 evidence must come from the registered P2 development replay"
        )
    example = read_json(path)
    if (
        ref(example) != path.stem
        or qid not in plan["development_ids"]
        or (example["id"], example["split"], example["seed"], example["version"])
        != (qid, "dev", diagnosis_seed, previous["version"])
        or example["arms"]["P1"]["delivered"] is not True
        or [example["scores"][name]["score"] for name in ("original", "P1", "P2")]
        != [0, 1, 0]
    ):
        raise ValueError(
            "P3 requires the registered beneficial, source-grounded P1 development example"
        )
    evidence = dict(
        member=qid,
        system=system,
        seed=diagnosis_seed,
        split="dev",
        plan_ref=ref(plan),
        evidence_ref=ref(example),
        path=str(path.relative_to(root)),
    )
    trial_dir = root / "prompt-trials/P3" / system
    versions = trial_dir / "versions"
    parent = save_new(versions, load(p2 / "versions", previous["version"]))
    version = revise(
        versions,
        parent,
        [
            dict(
                kind="set_section",
                target="submission_check",
                value=P3_CHECK,
                source="feedback",
                evidence_refs=[ref(example)],
            )
        ],
        [evidence],
        plan_ref=ref(plan),
    )
    # Use the first six already scheduled development members at both seeds.
    # This selection cannot depend on how P3 answers or on a held-out grade.
    ids = plan["development_ids"][:6]
    registry = dict(
        parent=parent,
        version=version,
        development_evidence=evidence,
        pilot=qid,
        replication_ids=[q for q in ids if q != qid],
        planned_ids=ids,
        planned_seeds=cfg["seeds"],
    )
    bind(trial_dir / "revision.json", registry)
    policies = dict(
        POLICY_PRESETS, P2=load(versions, parent), P3=load(versions, version)
    )
    folders = {
        q: work_directory(root, "dev", "longmemeval", system, q, seed, "discovery")
        / "paired"
        for q in ids
    }
    return replay(root, system, seed, cfg, folders, policies, trial_dir, registry)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--revision", choices=("P2", "P3"), default="P2")
    p.add_argument(
        "--policy-origin",
        type=Path,
        help="Registered parent containing the original P2 evidence",
    )
    args = p.parse_args()
    if args.revision == "P3":
        p3_trial(args.root, args.seed)
    else:
        trial(
            args.root,
            seed=args.seed,
            count=args.count,
            policy_origin=args.policy_origin,
        )


if __name__ == "__main__":
    main()
