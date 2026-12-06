"""Offline memory bank and system policy maintenance for one completed window."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from math import fsum

from .benchmark_native import read_json
from .evidence import diagnose, verify
from .maintenance_memory import apply_decision, transplant
from .policies import StageProposalPolicy, parse
from .reasoningbank_components import MEMORY_OPERATION_PROMPT
from .reasoningbank_stages import (
    DELIVERIES, EXPANDED_RECALL, LEXICAL_HISTORY, NATIVE, candidate_units, coverage, expectations, ranges_for, saved_capture,
)
from .reasoningbank_system_operations import SYSTEM_OPERATION_PROMPT
from .records import ContextObservation, DecisionSnapshot, plain, publish_json, ref
from .stage_aggregation import aggregate_reports
from .stage_analysis import search_arms, search_results
from .stage_replay import StagePatch
from .trajectory_quality import repairable, score_result
from .trajectory_v3 import trajectory_input


REPLAY_GATES = ("strict", "window-net", "answer-net")
SYSTEM_STAGES = ("delivery", "rank", "recall")
MINOR_REGRESSION_LIMITS = {"quality_gain": 0.25, "groundedness_gain": 1, "answer_quality_gain": 1}


def passes_replay_gate(pairs, gate):
    if gate == "answer-net":
        return (bool(pairs) and all(p.get("comparable") for p in pairs)
                and fsum(p["answer_quality_gain"] for p in pairs) > 0)
    if all(p["valid"] for p in pairs):
        return True
    if gate != "window-net" or any(not (p["valid"] or p.get("comparable")) for p in pairs):
        return False
    for metric, limit in MINOR_REGRESSION_LIMITS.items():
        deltas = [p.get(metric, 0) for p in pairs]
        if min(deltas) < -limit or fsum(deltas) < 0:
            return False
    return True


def artifact(path, inputs, compute):
    input_ref = ref(inputs)
    if not path.exists():
        publish_json(path, dict(input_ref=input_ref, value=compute()))
    envelope = read_json(path)
    if envelope["input_ref"] != input_ref:
        raise ValueError(f"Saved result belongs to different inputs: {path}")
    return envelope["value"]


def decision_from(raw, trace_ref):
    decision = parse(raw, require_rationale=True)
    if decision["decision"] == "NOOP":
        return decision
    decision = deepcopy(decision)
    proposal = decision["proposal"]
    if proposal["kind"] != "memory_operations":
        raise ValueError("Memory Operation must target the procedural bank")
    for op in proposal["operations"]:
        if (op["kind"] not in {"ADD", "UPDATE", "DELETE"} or op["scope"] != "U"
                or not isinstance(op["targets"], list) or len(op["targets"]) != 1
                or not isinstance(op["targets"][0], str) or op["targets"][0].startswith("history:")):
            raise ValueError("Allowed operations are ADD, UPDATE, and DELETE on procedural units")
        if op["kind"] in {"ADD", "UPDATE"}:
            fields = op["values"].get("fields", {})
            text = fields.get("Content")
            # The writer and editor share the same procedural bank schema.
            if not isinstance(text, str) or not text.strip() or set(fields) - {"Content", "Provenance"}:
                raise ValueError("Expected procedural Content")
            fields["Provenance"] = trace_ref
        if op["kind"] == "ADD":
            if op["targets"][0].startswith("episode:"):
                raise ValueError("Episode unit IDs are reserved for native writes")
            if op["values"].get("position") != 0:
                raise ValueError("Procedural ADD must use position 0")
    return decision


def stage_findings(snapshot, checkpoint, records, anchors):
    prepared = snapshot.original_observation.prepared
    seen = coverage(ranges_for(snapshot.retrieval, prepared, checkpoint.source), anchors)
    observed_stage = "index" if checkpoint.start == "recall" else "recall"
    observed = checkpoint.source.store if checkpoint.start == "recall" else checkpoint.source
    source = dict(stage=observed_stage, output=observed, output_ref=ref(observed))
    return seen, diagnose([source, *records], prepared, expectations(anchors, seen), prepared)


class WindowController:
    memory_operation_prompt = MEMORY_OPERATION_PROMPT

    def __init__(self, runtime, scorer, locator, operation, archive, *, threshold=0.75, memory_attempts=3,
                 replay_seeds=None, replay_gate="strict", system_stages=("delivery",), system_operation=None,
                 prompt_evolution=None):
        self.runtime, self.scorer, self.locator, self.operation = runtime, scorer, locator, operation
        self.archive, self.threshold, self.memory_attempts = archive, threshold, memory_attempts
        self.replay_seeds = replay_seeds
        self.replay_gate = replay_gate
        self.system_stages = system_stages
        self.system_operation = system_operation
        self.prompt_evolution = prompt_evolution
        self.prompt_guidance = {}

    def assess(self, row, folder):
        result = row["result"]
        snapshot, checkpoint = saved_capture(result)
        packet = artifact(folder / "diagnosis.json", ref(result), lambda: dict(
            quality=score_result(self.scorer, checkpoint.query.text, dict(result, snapshot=snapshot)),
            evidence=self.locator.locate(checkpoint)))
        observed = self.archive.read(row["version_ref"])
        pipeline = self.runtime.stage_harness(observed.delivery, observed.rank, observed.recall).pipeline
        _, records = pipeline.execute(checkpoint, (), {})
        seen, findings = stage_findings(snapshot, checkpoint, records, packet["evidence"]["anchors"])
        missing = any(f["dropped_stage"] in {"context", "recall"} for f in findings)
        if missing:
            route = "system"
        elif repairable(packet["quality"], self.threshold):
            route = "memory"
        else:
            route = "noop"
        return dict(row=row, snapshot=snapshot, checkpoint=checkpoint, packet=packet,
                    seen=seen, findings=findings, route=route)

    def system_candidate(self, rows, current, folder):
        choices = {}
        if "delivery" in self.system_stages:
            choices.update(search_arms(dict(strategies={"delivery": tuple(DELIVERIES)},
                                            current_delivery=current.delivery, fused=(), disabled=())))
        if "rank" in self.system_stages:
            choices.update({f"rank/{rank}": [StagePatch("rank", rank)]
                            for rank in (NATIVE, LEXICAL_HISTORY) if rank != current.rank})
        if "recall" in self.system_stages and current.recall == NATIVE:
            choices[f"recall/{EXPANDED_RECALL}"] = [StagePatch("recall", EXPANDED_RECALL)]
        rules = []
        for (patch,) in choices.values():
            if patch.stage == "recall":
                rules.append(dict(stage="recall", patch_stage="recall", strategy=patch.strategy, observed=False,
                                  dropped_stage="recall", context_status="fail", when_stages={"index": True},
                                  basis="Relevant evidence in the BGE pool excluded by the recall limit"))
            else:
                rules.append(dict(stage="context", patch_stage=patch.stage, strategy=patch.strategy, observed=False,
                                  dropped_stage="context", context_status="fail", when_stages={"rank": True},
                                  basis="Relevant recalled evidence lost at delivery"))
        proposer = StageProposalPolicy(rules)
        affected = [row for row in rows if row["route"] == "system"]
        reports, support = [], defaultdict(list)
        if len(affected) < 2:
            return [], dict(status="no_shared_delivery_defect", affected=len(affected))
        if not choices:
            return [], dict(status="no_system_alternative", affected=len(affected))
        for item in rows:
            snapshot, checkpoint = item["snapshot"], item["checkpoint"]
            evidence = item["packet"]["evidence"]
            ident = checkpoint.query.id
            proposals = proposer.propose(item["findings"])
            proposed = {p["patch"] for p in proposals}
            anchors = evidence["anchors"]
            specs = expectations(anchors, item["seen"])
            names = {name for name, patches in choices.items() if patches[0] in proposed}
            # Search every allowed alternative on every task so protected evidence is
            # checked even on tasks that did not generate a proposal.
            replay = artifact(folder / ident / "stage-search.json",
                              [ref(checkpoint), current.delivery, current.rank, current.recall, specs, plain(choices)],
                              lambda: self.runtime.stage_harness(current.delivery, current.rank, current.recall).run(
                                  checkpoint, snapshot.context_seed, current.policy, snapshot,
                                  arms=dict(baseline=[], **choices), task_id=ident,
                                  comparisons=[("baseline", name, specs, {patches[0].stage: True})
                                               for name, patches in choices.items()]))
            reports.append((ident, dict(system=checkpoint.system, case={"id": ident}, stage_replay=replay)))
            if replay["status"] != "completed":
                continue
            for result in search_results(replay)["candidates"]:
                name = result["arm"]
                patch = choices[name][0]
                comparison = next(c for c in replay["comparisons"] if c["arms"][1] == name)
                support[name].append(dict(task_id=ident, gain=result["coverage_gain"],
                    regressions=result["regressions"], eligible=result["eligible"] and name in names,
                    effect=next(c["status"] for c in comparison["stage_effect_checks"]
                                if c["stage"] == patch.stage),
                    evidence_refs=[dict(rule_ref=p["rule_ref"], stage_ref=p["evidence_ref"],
                                        expectation_ref=ref(p["expectation"]))
                                   for p in proposals if p["patch"] == patch],
                    comparison_ref=ref(comparison), replay_ref=ref(replay)))
        aggregate = aggregate_reports(reports)
        eligible = [
            name for name, reviews in support.items()
            if len(reviews) == len(rows) and sum(r["eligible"] and r["effect"] == "pass" for r in reviews) >= 2
            and all(not r["regressions"] for r in reviews)
        ]
        eligible.sort(key=lambda name: (-sum(r["gain"] for r in support[name]), name))
        candidates = [(name.removeprefix("delivery/"), choices[name][0]) for name in eligible]
        return candidates, dict(status="stage_candidate" if candidates else "stage_rejected",
                                candidates=[name for name, _ in candidates], support=dict(support),
                                aggregation=aggregate)

    def pair(self, item, historical, candidate, seed, folder, preserve=(), baseline=None):
        snapshot, checkpoint = item["snapshot"], item["checkpoint"]
        ident = checkpoint.query.id
        official = snapshot.original_observation.prepared
        patches = [StagePatch(stage, getattr(candidate, stage)) for stage in SYSTEM_STAGES
                   if getattr(candidate, stage) != getattr(historical, stage)]
        replay = self.runtime.stage_harness(historical.delivery, historical.rank, historical.recall, patches=patches)
        hits, _ = replay.pipeline.execute(checkpoint, (), {})
        original_retrieval, original_prepared, _ = replay.prepare_delivery(
            hits, snapshot.context_seed, historical.policy, historical.delivery)
        if ref(original_prepared) != ref(official) or ref(original_retrieval) != ref(snapshot.retrieval):
            raise ValueError("Cannot reproduce the recorded baseline from its checkpoint")
        if candidate.state == historical.state:
            upstream = [p for p in patches if p.stage != "delivery"]
            if upstream:
                hits, _ = replay.pipeline.execute(checkpoint, upstream, {})
            retrieval, prepared, _ = replay.prepare_delivery(hits, snapshot.context_seed, candidate.policy,
                                                               candidate.delivery)
            changed = DecisionSnapshot(retrieval, prepared.visible, ContextObservation(prepared),
                                       snapshot.context_seed)
            changed_checkpoint = checkpoint
        else:
            task = item["row"]["task"]
            if self.system_operation is None:
                changed, detail = self.runtime.capture(candidate, task)
            else:
                changed, detail = self.runtime.capture_with_edited_bank(candidate, task, checkpoint)
            _, changed_checkpoint = saved_capture(plain(dict(snapshot=changed, stage_trace=detail)))
        modified = changed.original_observation.prepared
        artifact(folder / "modified-capture.json", [ref(candidate), ref(checkpoint), ident],
                 lambda: dict(snapshot=changed, checkpoint=changed_checkpoint))
        anchors = item["packet"]["evidence"]["anchors"]
        delivered = ranges_for(changed.retrieval, modified, changed_checkpoint.source)
        after = coverage(delivered, anchors)
        rank = {"absent": 0, "partial": 1, "complete": 2}
        loss = any(rank[a] > rank[b] for a, b in zip(item["seen"], after, strict=True))
        gain = after.count("complete") - item["seen"].count("complete")
        recovered = [finding["expectation_ref"] for old, new, finding in
                     zip(item["seen"], after, item["findings"], strict=True)
                     if old != "complete" and new == "complete"]
        preserved = all(row["status"] == "pass" for row in verify(modified, [
            dict(kind="evidence_present", text=text) for text in preserve]))
        if checkpoint.system == "expel" and all(getattr(candidate, stage) == getattr(historical, stage)
                                               for stage in SYSTEM_STAGES):
            earlier = ranges_for(snapshot.retrieval, official, checkpoint.source)
            factual = [dict(source=key, start=start, end=end)
                       for key, ranges in earlier.items() if key.startswith("history:") for start, end in ranges]
            preserved = preserved and all(status == "complete" for status in coverage(delivered, factual))
        result = dict(task_id=ident, seed=seed, evidence_before=item["seen"], evidence_after=after,
                      coverage_gain=gain, recovered_evidence=recovered,
                      before_context_ref=ref(official), after_context_ref=ref(modified),
                      evidence_preserved=not loss and preserved,
                      evidence_located=item["packet"]["evidence"]["status"] == "located")
        if official.policy != modified.policy:
            raise ValueError("The registered context budget must match on both sides")
        evidence_ok = result["evidence_located"] and result["evidence_preserved"]
        if official.payload == modified.payload and (result["evidence_preserved"] or self.replay_gate == "answer-net"):
            return dict(result, valid=True, comparable=True, improved=False, quality_gain=0, groundedness_gain=0,
                        answer_quality_gain=0, reason="identical_task_input")
        if self.replay_gate != "answer-net" and not evidence_ok:
            return dict(result, valid=False, improved=False, quality_gain=0, groundedness_gain=0)

        def evaluate(snap, path):
            context = snap.original_observation.prepared
            trace = artifact(path / "answer.json", [ref(context), ident, seed],
                             lambda: self.runtime.answer(context, ident, seed))
            quality = artifact(path / "quality.json", [ref(trace), ref(snap)],
                               lambda: score_result(self.scorer, checkpoint.query.text,
                                                    dict(trace=trace, snapshot=snap))) if trace["delivery_verified"] else {}
            return trace, quality

        left, a = evaluate(snapshot, baseline or folder / "before")
        right, b = evaluate(changed, folder / "after")
        metrics_a = [a.get("quality"), a.get("dimensions", {}).get("evidence_grounding"),
                     a.get("dimensions", {}).get("answer_quality")]
        metrics_b = [b.get("quality"), b.get("dimensions", {}).get("evidence_grounding"),
                     b.get("dimensions", {}).get("answer_quality")]
        required_metrics = slice(-1, None) if self.replay_gate == "answer-net" else slice(None)
        comparable = (a.get("status") == b.get("status") == "scored"
                      and left["initial_state_ref"] == right["initial_state_ref"]
                      and left["execution_config"] == right["execution_config"]
                      and left["budgets"] == right["budgets"]
                      and None not in metrics_a[required_metrics] and None not in metrics_b[required_metrics])
        deltas = [y - x if comparable and None not in (x, y) else 0
                  for x, y in zip(metrics_a, metrics_b, strict=True)]
        return dict(result, comparable=comparable, valid=comparable and min(deltas) >= 0,
                    improved=any(d > 0 for d in deltas),
                    quality_gain=deltas[0], groundedness_gain=deltas[1], answer_quality_gain=deltas[2],
                    metrics_before=metrics_a, metrics_after=metrics_b,
                    before_trace_ref=ref(left), after_trace_ref=ref(right))

    def validate(self, items, folder, seed, *, patch=None, edit=None, baseline=None, witnesses=(),
                 memory_replay=()):
        pairs = []
        for item in items:
            ident = item["row"]["task"]["id"]
            historical = self.archive.read(item["row"]["version_ref"])
            candidate = replace(historical, **{patch.stage: patch.strategy}) if patch else historical
            preserve = ()
            if edit:
                before, after, source, required = edit
                # A later experience cannot be edited in an earlier version where
                # it did not exist. Project the patch only onto applicable units.
                past_ids = {u.id for u in historical.state.U}
                source_ids = {u.id for u in before.state.U}
                absent = source_ids - past_ids
                if absent:
                    before = replace(before, state=replace(before.state, U=tuple(
                        u for u in before.state.U if u.id not in absent)))
                    after = replace(after, state=replace(after.state, U=tuple(
                        u for u in after.state.U if u.id not in absent)))
                try:
                    candidate = transplant(before, after, candidate, use_patch_position=self.runtime.system == "reasoningbank")
                except ValueError as exc:
                    pairs.extend(dict(task_id=ident, seed=replay_seed, valid=False, improved=False,
                                      error=str(exc)) for replay_seed in self.replay_seeds or (seed,))
                    continue
                if source == ident:
                    preserve = required
            for replay_seed in self.replay_seeds or (seed,):
                path = folder / ident / str(replay_seed)
                try:
                    pair = artifact(path / "pair.json", [item["row"]["version_ref"], ref(candidate),
                                    ref(item["row"]["result"]), ref(item["packet"]), replay_seed, preserve],
                                    lambda: self.pair(item, historical, candidate, replay_seed, path, preserve,
                                                      baseline / ident / str(replay_seed) if baseline else None))
                except (ValueError, RuntimeError, OSError) as exc:
                    pair = dict(task_id=ident, seed=replay_seed, valid=False, improved=False, error=str(exc))
                pairs.append(pair)
        improving = {p["task_id"] for p in pairs if p["improved"]}
        expected = len(items) * len(self.replay_seeds or (seed,))
        memory_recovered = {(p["task_id"], p["seed"], evidence) for p in memory_replay
                            for evidence in p.get("recovered_evidence", [])}
        cited = {(w["task_id"], w["evidence_ref"]) for w in witnesses}
        supports_hypothesis = not cited or any(
            (p["task_id"], evidence) in cited and (p["task_id"], p["seed"], evidence) not in memory_recovered
            for p in pairs for evidence in p.get("recovered_evidence", []))
        # Memory edits must improve their source task. System policies must
        # improve delivery across the window and help at least one task behavior.
        accepted = bool(pairs) and len(pairs) == expected and passes_replay_gate(pairs, self.replay_gate)
        if accepted and self.replay_gate != "answer-net":
            accepted = (bool(improving)
                        and (not patch or (supports_hypothesis and sum(p["coverage_gain"] for p in pairs) > 0))
                        and (not edit or edit[2] in improving))
        return dict(status="accepted" if accepted else "rejected", gate=self.replay_gate, pairs=pairs,
                    expected_pairs=expected, improving_tasks=sorted(improving),
                    supports_hypothesis=supports_hypothesis)

    def propose(self, row, snapshot, historical, assessment, path, guidance=()):
        trace = row["result"]["trace"]
        name = f"proposal-{ref(guidance)[:16]}.json" if guidance else "proposal.json"
        options = {"guidance": guidance} if guidance else {}
        proposal = artifact(path / name, [ref(row), ref(assessment), guidance],
                            lambda: self.operation.decide(snapshot,
                                trajectory_input(row["task"]["question"], trace, snapshot), assessment, **options))
        decision = decision_from(proposal, ref(trace))
        return decision, apply_decision(historical, snapshot, decision)

    def maintain(self, completed, current, seed, folder):
        # This method has no task provider. All inputs are frozen records from one arm/window.
        items = [self.assess(row, folder / row["task"]["id"]) for row in completed]
        if self.system_operation is not None:
            version, maintenance = self.compare_operations(items, current, seed, folder, self.prompt_guidance)
            if self.prompt_evolution is None:
                return version, maintenance
            return self.evolve_prompts(items, current, seed, folder, version, maintenance)
        choices, system = self.system_candidate(items, current, folder)
        policy_patch = None
        system["task_replay_candidates"] = {}
        for name, patch in choices:
            check = self.validate(items, folder / "system-task-replay" / name, seed, patch=patch)
            system["task_replay_candidates"][name] = check
            if check["status"] == "accepted":
                policy_patch = patch
                system[f"accepted_{patch.stage}"] = patch.strategy
                break
        operations, selected = [], None
        for item in [r for r in items if r["route"] == "memory"][:self.memory_attempts]:
            ident = item["row"]["task"]["id"]
            try:
                proposal = self.propose_memory(item, current, folder)
                if proposal is None:
                    operations.append(dict(task_id=ident, status="noop"))
                    continue
                edit, projected, decision_ref = proposal
                evaluation = self.validate(items, folder / ident / "memory-task-replay", seed, edit=edit)
                operations.append(dict(task_id=ident, decision_ref=decision_ref,
                                       candidate_ref=self.archive.save(projected), **evaluation))
                if evaluation["status"] == "accepted":
                    selected = edit, projected
                    break
            except (ValueError, TypeError, IndexError, RuntimeError, OSError, KeyError) as exc:
                operations.append(dict(task_id=ident, status="proposal_error", error=str(exc)))
        joint = None
        if policy_patch and selected:
            joint = self.validate(items, folder / "joint-task-replay", seed, patch=policy_patch, edit=selected[0])
            if joint["status"] != "accepted":
                # Favor the verified system improvement when the combination regresses.
                selected = None
        new = selected[1] if selected else current
        if policy_patch:
            new = replace(new, **{policy_patch.stage: policy_patch.strategy})
        return new, dict(self.maintenance_record(items, current, new), system=system, operations=operations, joint=joint)

    def propose_memory(self, item, current, folder, guidance=()):
        row, snapshot = item["row"], item["snapshot"]
        ident = row["task"]["id"]
        historical = self.archive.read(row["version_ref"])
        quality = item["packet"]["quality"]
        assessment = {k: quality.get(k) for k in
                      ("profile", "overall_score", "dimensions", "reason", "observed_issue")}
        decision, candidate = self.propose(row, snapshot, historical, assessment, folder / ident, guidance)
        if decision["decision"] == "NOOP":
            return None
        projected = transplant(historical, candidate, current, use_patch_position=self.runtime.system == "reasoningbank")
        if projected.state == current.state:
            return None
        return (historical, candidate, ident, decision["must_preserve"]), projected, ref(decision)

    def compare_operations(self, items, current, seed, folder, guidance):
        system = self.propose_system(items, current, folder, guidance.get("system_operation", ()))
        operations, edits = [], []
        # The two agents can propose fixes for the same completed task.
        low_quality = [item for item in items if repairable(item["packet"]["quality"], self.threshold)]
        for item in low_quality[:self.memory_attempts]:
            ident = item["row"]["task"]["id"]
            try:
                candidate = self.propose_memory(item, current, folder, guidance.get("memory_operation", ()))
                if candidate is None:
                    operations.append(dict(task_id=ident, status="noop"))
                    continue
                edit, projected, decision_ref = candidate
                edits.append((f"{ident}-{ref(edit)[:16]}", edit, projected))
                operations.append(dict(task_id=ident, status="proposed", decision_ref=decision_ref,
                                       candidate_ref=self.archive.save(projected)))
            except (ValueError, TypeError, IndexError, RuntimeError, OSError, KeyError) as exc:
                operations.append(dict(task_id=ident, status="proposal_error", error=str(exc)))

        patches = [(f"system-{ref([p['stage'], p['strategy']])[:16]}",
                    StagePatch(p["stage"], p["strategy"]), p["witnesses"])
                   for p in system["proposals"]]
        replays, ranked, memory_replays = [], [], {}

        def replay(arm, patch=None, memory=None):
            system_id, change, witnesses = patch if patch else (None, None, ())
            memory_id, edit, version = memory if memory else (None, None, current)
            if change:
                version = replace(version, **{change.stage: change.strategy})
            name = "-".join(part for part in (system_id, memory_id) if part)
            check = self.validate(items, folder / "controlled-replay" / arm / name, seed,
                                  patch=change, edit=edit, witnesses=witnesses,
                                  baseline=folder / "controlled-replay" / "baseline",
                                  memory_replay=memory_replays[memory_id] if arm == "joint" else ())
            if arm == "memory_only":
                memory_replays[memory_id] = check["pairs"]
            metrics = {metric: fsum(p.get(metric, 0) for p in check["pairs"])
                       for metric in ("answer_quality_gain", "groundedness_gain", "quality_gain", "coverage_gain")}
            record = dict(arm=arm, candidate=name, system_id=system_id, memory_id=memory_id,
                          patch=plain(change), candidate_ref=self.archive.save(version), metrics=metrics, **check)
            replays.append(record)
            if check["status"] == "accepted":
                complexity = int(change is not None) + int(edit is not None)
                ranked.append((tuple(metrics.values()), -complexity, record, version))

        for memory in edits:
            replay("memory_only", memory=memory)
        for patch in patches:
            replay("system_only", patch=patch)
        for patch in patches:
            for memory in edits:
                replay("joint", patch=patch, memory=memory)
        if ranked:
            _, _, winner, new = max(ranked, key=lambda entry: entry[:2])
            selected = {k: winner[k] for k in ("arm", "candidate", "patch", "candidate_ref", "metrics")}
            if winner["patch"]:
                patch = winner["patch"]
                system[f"accepted_{patch['stage']}"] = patch["strategy"]
        else:
            new, selected = current, dict(arm="noop", candidate_ref=self.archive.save(current))
        return new, dict(self.maintenance_record(items, current, new), system=system, operations=operations,
                         controlled_replay=dict(trials=replays, selected=selected))

    def propose_system(self, items, current, folder, guidance=()):
        if not items:
            return dict(status="no_observed_traces", proposals=[])
        traces = []
        for item in items:
            row, checkpoint = item["row"], item["checkpoint"]
            recorded = row["result"]["stage_trace"]
            prepared = item["snapshot"].original_observation.prepared
            journeys = [dict(evidence_ref=f["expectation_ref"], source=anchor["source"],
                             quote=anchor["quote"], source_start=anchor["start"], source_end=anchor["end"],
                             coverage=status, loss_intervals=f["loss_intervals"],
                             hops=[{k: hop.get(k) for k in ("stage", "observed", "reason")}
                                   for hop in f["stages"]])
                        for f, anchor, status in zip(item["findings"], item["packet"]["evidence"]["anchors"],
                                                     item["seen"], strict=True)]
            candidates = [dict(unit_id=u.id, retrieval_score=u.native.get("retrieval_score"),
                               characters=len(u.fields["Content"])) for u in candidate_units(checkpoint.source)
                          if u.native.get("immutable_history")]
            ranking = next(record for record in recorded["stages"] if record["stage"] == "rank")
            traces.append(dict(task_id=checkpoint.query.id, objective=checkpoint.query.text,
                               stages=[{k: record[k] for k in ("stage", "strategy", "input_ref", "output_ref")
                                        if k in record} for record in recorded["stages"]],
                               candidates=candidates, ranked_units=ranking["ranked_units"],
                               memory_chars=prepared.policy.memory_chars, source_ranges=recorded["source_ranges"],
                               truncations=prepared.truncations, evidence_status=item["packet"]["evidence"]["status"],
                               evidence_journeys=journeys))
        policy = {stage: getattr(current, stage) for stage in SYSTEM_STAGES}
        name = f"system-proposals-{ref(guidance)[:16]}.json" if guidance else "system-proposals.json"
        options = {"guidance": guidance} if guidance else {}
        return artifact(folder / name, [traces, policy, self.system_stages, guidance],
                        lambda: self.system_operation.propose(traces, policy, self.system_stages, **options))

    def evolve_prompts(self, items, current, seed, folder, version, maintenance):
        guidance = self.prompt_guidance
        cases = []
        for item in items:
            quality = item["packet"]["quality"]
            if quality["status"] != "scored":
                continue
            losses = [gap for finding in item["findings"] for gap in finding["loss_intervals"]]
            if not losses and not repairable(quality, self.threshold):
                continue
            cases.append(dict(task_id=item["checkpoint"].query.id, quality=quality.get("quality"),
                              answer_quality=quality.get("dimensions", {}).get("answer_quality"),
                              observed_issue=quality.get("observed_issue"), reason=quality.get("reason"),
                              losses=losses))
        if len(cases) < 2:
            result = dict(status="insufficient_feedback", guidance=guidance)
            return version, dict(maintenance, prompt_evolution=result)
        replay = maintenance["controlled_replay"]
        case_ids = {case["task_id"] for case in cases}
        trials = [dict(arm=t["arm"], candidate=t["candidate"], status=t["status"],
                       metrics=t["metrics"], patch=t["patch"],
                       cases=[dict(task_id=p["task_id"], answer_quality_gain=p.get("answer_quality_gain"),
                                   coverage_gain=p.get("coverage_gain"))
                              for p in t["pairs"] if p.get("comparable") and p["task_id"] in case_ids])
                  for t in replay["trials"]]
        prompts = dict(memory_operation=self.memory_operation_prompt, system_operation=SYSTEM_OPERATION_PROMPT)
        system_proposals = [{key: p[key] for key in ("hypothesis", "stage", "parameters", "witnesses")}
                            for p in maintenance["system"]["proposals"]]
        feedback = dict(cases=cases, trials=trials, selected=replay["selected"], system_proposals=system_proposals)
        proposal = artifact(folder / "prompt-revision.json", [prompts, guidance, feedback],
                            lambda: self.prompt_evolution.revise(prompts, guidance, feedback))
        result = dict(status=proposal["status"], guidance=guidance, proposal_ref=ref(proposal))
        if proposal["status"] == "proposed":
            revision = proposal["revision"]
            revised = dict(guidance, **{revision["role"]: revision["guidance"]})
            trial_version, trial = self.compare_operations(items, current, seed, folder, revised)
            before = replay["selected"].get("metrics", {}).get("answer_quality_gain", 0)
            after = trial["controlled_replay"]["selected"].get("metrics", {}).get("answer_quality_gain", 0)
            accepted = after > before
            result.update(status="accepted" if accepted else "rejected", revision=revision,
                          guidance=revised if accepted else guidance, before=before, after=after,
                          baseline_selected=replay["selected"])
            artifact(folder / "prompt-replay.json", [ref(maintenance), ref(proposal)], lambda: trial)
            if accepted:
                self.prompt_guidance = revised
                version, maintenance = trial_version, trial
        return version, dict(maintenance, prompt_evolution=result)

    @staticmethod
    def maintenance_record(items, current, new):
        return dict(routes=[dict(task_id=i["row"]["task"]["id"], route=i["route"], findings=i["findings"],
                                 quality_status=i["packet"]["quality"]["status"]) for i in items],
                    committed=dict(bank=new.state != current.state,
                                   policy=any(getattr(new, stage) != getattr(current, stage)
                                              for stage in SYSTEM_STAGES)))
