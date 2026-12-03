"""Offline Memory Bank and delivery policy maintenance for one completed window."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import replace

from .benchmark_native import read_json
from .evidence import diagnose, verify
from .maintenance_memory import apply_decision, transplant
from .policies import StageProposalPolicy, parse
from .reasoningbank_stages import DELIVERIES, coverage, expectations, ranges_for, saved_capture
from .records import ContextObservation, DecisionSnapshot, plain, publish_json, ref
from .stage_aggregation import aggregate_reports
from .stage_analysis import search_arms, search_results
from .stages import native_rank, retrieve_snapshot
from .trajectory_quality import repairable, score_result
from .trajectory_v3 import trajectory_input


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


def stage_findings(snapshot, checkpoint, anchors):
    prepared = snapshot.original_observation.prepared
    seen = coverage(ranges_for(snapshot.retrieval, prepared, checkpoint.source), anchors)
    # The checkpoint starts at rank. Its recall records are already realized upstream.
    ranked = retrieve_snapshot(checkpoint.source, native_rank(checkpoint.source, checkpoint.top_n),
                               checkpoint.top_n)
    records = [dict(stage="recall", output=checkpoint.source, output_ref=ref(checkpoint.source)),
               dict(stage="rank", output=ranked, output_ref=ref(ranked))]
    return seen, diagnose(records, prepared, expectations(anchors, seen), prepared)


class WindowController:
    def __init__(self, runtime, scorer, locator, operation, archive, *, threshold=0.75, memory_attempts=3,
                 replay_seeds=None):
        self.runtime, self.scorer, self.locator, self.operation = runtime, scorer, locator, operation
        self.archive, self.threshold, self.memory_attempts = archive, threshold, memory_attempts
        self.replay_seeds = replay_seeds

    def assess(self, row, folder):
        result = row["result"]
        snapshot, checkpoint = saved_capture(result)
        packet = artifact(folder / "diagnosis.json", ref(result), lambda: dict(
            quality=score_result(self.scorer, checkpoint.query.text, dict(result, snapshot=snapshot)),
            evidence=self.locator.locate(checkpoint)))
        seen, findings = stage_findings(snapshot, checkpoint, packet["evidence"]["anchors"])
        missing = any(f["dropped_stage"] == "context" for f in findings)
        if missing:
            route = "system"
        elif repairable(packet["quality"], self.threshold):
            route = "memory"
        else:
            route = "noop"
        return dict(row=row, snapshot=snapshot, checkpoint=checkpoint, packet=packet,
                    seen=seen, findings=findings, route=route)

    def system_candidate(self, rows, current, folder):
        choices = search_arms(dict(strategies={"delivery": tuple(DELIVERIES)},
                                   current_delivery=current.delivery, fused=(), disabled=()))
        rules = [dict(stage="context", patch_stage="delivery", strategy=patches[0].strategy, observed=False,
                      dropped_stage="context", context_status="fail",
                      when_stages={"rank": True}, basis="Relevant recalled evidence lost at delivery")
                 for patches in choices.values()]
        proposer = StageProposalPolicy(rules)
        affected = [row for row in rows if row["route"] == "system"]
        reports, support = [], defaultdict(list)
        if len(affected) < 2:
            return [], dict(status="no_shared_delivery_defect", affected=len(affected))
        for item in rows:
            snapshot, checkpoint = item["snapshot"], item["checkpoint"]
            evidence = item["packet"]["evidence"]
            ident = checkpoint.query.id
            proposals = proposer.propose(item["findings"])
            proposed = {p["patch"].strategy for p in proposals}
            anchors = evidence["anchors"]
            specs = expectations(anchors, item["seen"])
            names = {name: patches for name, patches in choices.items() if patches[0].strategy in proposed}
            # Search every allowed alternative on every task so protected evidence is
            # checked even on tasks that did not generate a proposal.
            replay = artifact(folder / ident / "stage-search.json",
                              [ref(checkpoint), current.delivery, specs, plain(choices)],
                              lambda: self.runtime.stage_harness(current.delivery).run(
                                  checkpoint, snapshot.context_seed, current.policy, snapshot,
                                  arms=dict(baseline=[], **choices), task_id=ident,
                                  comparisons=[("baseline", name, specs, {"delivery": True})
                                               for name in choices]))
            reports.append((ident, dict(system=checkpoint.system, case={"id": ident}, stage_replay=replay)))
            if replay["status"] != "completed":
                continue
            for result in search_results(replay)["candidates"]:
                name = result["arm"]
                strategy = choices[name][0].strategy
                comparison = next(c for c in replay["comparisons"] if c["arms"][1] == name)
                support[name].append(dict(task_id=ident, gain=result["coverage_gain"],
                    regressions=result["regressions"], eligible=result["eligible"] and name in names,
                    effect=next(c["status"] for c in comparison["stage_effect_checks"]
                                if c["stage"] == "delivery"),
                    evidence_refs=[dict(rule_ref=p["rule_ref"], stage_ref=p["evidence_ref"],
                                        expectation_ref=ref(p["expectation"]))
                                   for p in proposals if p["patch"].strategy == strategy],
                    comparison_ref=ref(comparison), replay_ref=ref(replay)))
        aggregate = aggregate_reports(reports)
        eligible = [
            name for name, reviews in support.items()
            if len(reviews) == len(rows) and sum(r["eligible"] and r["effect"] == "pass" for r in reviews) >= 2
            and all(not r["regressions"] for r in reviews)
        ]
        eligible.sort(key=lambda name: (-sum(r["gain"] for r in support[name]), name))
        strategies = [choices[name][0].strategy for name in eligible]
        return strategies, dict(status="stage_candidate" if strategies else "stage_rejected",
                                candidates=strategies, support=dict(support), aggregation=aggregate)

    def pair(self, item, historical, candidate, seed, folder, preserve=()):
        snapshot, checkpoint = item["snapshot"], item["checkpoint"]
        ident = checkpoint.query.id
        official = snapshot.original_observation.prepared
        replay = self.runtime.stage_harness(historical.delivery)
        hits, _ = replay.pipeline.execute(checkpoint, (), {})
        original_retrieval, original_prepared, _ = replay.prepare_delivery(
            hits, snapshot.context_seed, historical.policy, historical.delivery)
        if ref(original_prepared) != ref(official) or ref(original_retrieval) != ref(snapshot.retrieval):
            raise ValueError("Cannot reproduce the recorded baseline from its checkpoint")
        if candidate.state == historical.state:
            # System replay uses exactly the upstream input realized during the original task.
            retrieval, prepared, _ = replay.prepare_delivery(hits, snapshot.context_seed, candidate.policy,
                                                               candidate.delivery)
            changed = DecisionSnapshot(retrieval, prepared.visible, ContextObservation(prepared),
                                       snapshot.context_seed)
            changed_checkpoint = checkpoint
        else:
            changed, detail = self.runtime.capture(candidate, item["row"]["task"])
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
        preserved = all(row["status"] == "pass" for row in verify(modified, [
            dict(kind="evidence_present", text=text) for text in preserve]))
        if checkpoint.system == "expel" and candidate.delivery == historical.delivery:
            earlier = ranges_for(snapshot.retrieval, official, checkpoint.source)
            factual = [dict(source=key, start=start, end=end)
                       for key, ranges in earlier.items() if key.startswith("history:") for start, end in ranges]
            preserved = preserved and all(status == "complete" for status in coverage(delivered, factual))
        result = dict(task_id=ident, seed=seed, evidence_before=item["seen"], evidence_after=after,
                      coverage_gain=gain, before_context_ref=ref(official), after_context_ref=ref(modified),
                      evidence_preserved=not loss and preserved,
                      evidence_located=item["packet"]["evidence"]["status"] == "located")
        if official.policy != modified.policy:
            raise ValueError("The registered context budget must match on both sides")
        if result["evidence_preserved"] and official.payload == modified.payload:
            return dict(result, valid=True, improved=False, quality_gain=0, groundedness_gain=0,
                        reason="identical_task_input")
        if not result["evidence_located"] or not result["evidence_preserved"]:
            return dict(result, valid=False, improved=False, quality_gain=0, groundedness_gain=0)

        def evaluate(snap, path):
            context = snap.original_observation.prepared
            trace = artifact(path / "answer.json", [ref(context), ident, seed],
                             lambda: self.runtime.answer(context, ident, seed))
            quality = artifact(path / "quality.json", [ref(trace), ref(snap)],
                               lambda: score_result(self.scorer, checkpoint.query.text,
                                                    dict(trace=trace, snapshot=snap))) if trace["delivery_verified"] else {}
            return trace, quality

        left, a = evaluate(snapshot, folder / "before")
        right, b = evaluate(changed, folder / "after")
        metrics_a = [a.get("quality"), a.get("dimensions", {}).get("evidence_grounding"),
                     a.get("dimensions", {}).get("answer_quality")]
        metrics_b = [b.get("quality"), b.get("dimensions", {}).get("evidence_grounding"),
                     b.get("dimensions", {}).get("answer_quality")]
        comparable = (a.get("status") == b.get("status") == "scored"
                      and left["initial_state_ref"] == right["initial_state_ref"]
                      and left["execution_config"] == right["execution_config"]
                      and left["budgets"] == right["budgets"]
                      and None not in metrics_a and None not in metrics_b)
        deltas = [y - x for x, y in zip(metrics_a, metrics_b, strict=True)] if comparable else [0, 0, 0]
        return dict(result, valid=comparable and min(deltas) >= 0, improved=any(d > 0 for d in deltas),
                    quality_gain=deltas[0], groundedness_gain=deltas[1], answer_quality_gain=deltas[2],
                    metrics_before=metrics_a, metrics_after=metrics_b,
                    before_trace_ref=ref(left), after_trace_ref=ref(right))

    def validate(self, items, folder, seed, *, delivery=None, edit=None):
        pairs = []
        for item in items:
            historical = self.archive.read(item["row"]["version_ref"])
            candidate = replace(historical, delivery=delivery or historical.delivery)
            preserve = ()
            if edit:
                before, after, source, required = edit
                ident = item["row"]["task"]["id"]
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
                    pairs.append(dict(task_id=ident, valid=False, improved=False, error=str(exc)))
                    continue
                if source == ident:
                    preserve = required
            for replay_seed in self.replay_seeds or (seed,):
                ident = item["row"]["task"]["id"]
                path = folder / ident / str(replay_seed)
                try:
                    pair = artifact(path / "pair.json", [item["row"]["version_ref"], ref(candidate),
                                    ref(item["row"]["result"]), ref(item["packet"]), replay_seed, preserve],
                                    lambda: self.pair(item, historical, candidate, replay_seed, path, preserve))
                except (ValueError, RuntimeError, OSError) as exc:
                    pair = dict(task_id=ident, seed=replay_seed, valid=False, improved=False, error=str(exc))
                pairs.append(pair)
        improving = {p["task_id"] for p in pairs if p["improved"]}
        expected = len(items) * len(self.replay_seeds or (seed,))
        # Memory edits must improve their source task. System policies must
        # improve delivery across the window and help at least one task behavior.
        accepted = (
            bool(pairs) and len(pairs) == expected and all(p["valid"] for p in pairs)
            and bool(improving)
            and (not delivery or sum(p["coverage_gain"] for p in pairs) > 0)
            and (not edit or edit[2] in improving)
        )
        return dict(status="accepted" if accepted else "rejected", pairs=pairs,
                    expected_pairs=expected, improving_tasks=sorted(improving))

    def propose(self, row, snapshot, historical, assessment, path):
        trace = row["result"]["trace"]
        proposal = artifact(path / "proposal.json", [ref(row), ref(assessment)],
                            lambda: self.operation.decide(snapshot,
                                trajectory_input(row["task"]["question"], trace, snapshot), assessment))
        decision = decision_from(proposal, ref(trace))
        return decision, apply_decision(historical, snapshot, decision)

    def maintain(self, completed, current, seed, folder):
        # This method has no task provider. All inputs are frozen records from one arm/window.
        items = [self.assess(row, folder / row["task"]["id"]) for row in completed]
        choices, system = self.system_candidate(items, current, folder)
        strategy = None
        system["task_replay_candidates"] = {}
        for choice in choices:
            check = self.validate(items, folder / "system-task-replay" / choice, seed, delivery=choice)
            system["task_replay_candidates"][choice] = check
            if check["status"] == "accepted":
                strategy = choice
                system["accepted_delivery"] = choice
                break
        operations, selected = [], None
        for item in [r for r in items if r["route"] == "memory"][:self.memory_attempts]:
            row, snapshot = item["row"], item["snapshot"]
            ident = row["task"]["id"]
            historical = self.archive.read(row["version_ref"])
            quality = item["packet"]["quality"]
            assessment = {k: quality.get(k) for k in
                          ("profile", "overall_score", "dimensions", "reason", "observed_issue")}
            path = folder / ident
            try:
                decision, candidate = self.propose(row, snapshot, historical, assessment, path)
                if decision["decision"] == "NOOP":
                    operations.append(dict(task_id=ident, status="noop"))
                    continue
                projected = transplant(historical, candidate, current, use_patch_position=self.runtime.system == "reasoningbank")
                edit = historical, candidate, ident, decision["must_preserve"]
                evaluation = self.validate(items, path / "memory-task-replay", seed, edit=edit)
                operations.append(dict(task_id=ident, decision_ref=ref(decision),
                                       candidate_ref=self.archive.save(projected), **evaluation))
                if evaluation["status"] == "accepted":
                    selected = edit, projected
                    break
            except (ValueError, TypeError, IndexError, RuntimeError, OSError, KeyError) as exc:
                operations.append(dict(task_id=ident, status="proposal_error", error=str(exc)))
        joint = None
        if strategy and selected:
            joint = self.validate(items, folder / "joint-task-replay", seed, delivery=strategy, edit=selected[0])
            if joint["status"] != "accepted":
                # Favor the verified system improvement when the combination regresses.
                selected = None
        new = selected[1] if selected else current
        if strategy:
            new = replace(new, delivery=strategy)
        return new, dict(system=system, operations=operations, joint=joint,
                         routes=[dict(task_id=i["row"]["task"]["id"], route=i["route"],
                                      findings=i["findings"],
                                      quality_status=i["packet"]["quality"]["status"]) for i in items],
                         committed=dict(bank=new.state != current.state, policy=new.delivery != current.delivery))
