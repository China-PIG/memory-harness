"""Single attempt orchestrator; raw trajectory is sealed before learning."""

from dataclasses import asdict
from pathlib import Path
from time import monotonic

from .baselines import (
    BATCH,
    DEMO_TOP_N,
    PROMPTS,
    RB_LIMIT,
    ExpeLWriter,
    GoalRanker,
    GoalRetriever,
    ReasoningBankWriter,
)
from .core import (
    AgentTraceRecorder,
    PolicyBundle,
    SystemTraceRecorder,
    TaskInput,
    TrajectoryCollector,
    new_id,
)
from .memory import (
    ExperienceExtractor,
    InvalidMemoryOutput,
    MemoryDelivery,
    MemoryRanker,
    MemoryRetriever,
)
from .memory_trace import record_memory_trace
from .models import ModelError


def make_policy(a, cfg, prompt, fewshot, extract_prompt):
    def p(kind, value):
        return a.put(kind, value)

    system = cfg.get("system", "traceevo")
    write, retrieval, rank = {
        "traceevo": ("append-only-v1", "public_experience_json", "cosine-desc-id-asc-v1"),
        "reasoningbank": ("reasoningbank-items-v2", "historical_goal", "top-k-goals-v1"),
        "expel": ("expel-success-batch-v1", "rules_and_historical_goal", "importance-then-demos-v1"),
    }[system]
    extract_prompt = PROMPTS.get(system, extract_prompt)
    return a.put(
        "policy_bundle",
        asdict(
            PolicyBundle(
                p("prompt", {"version": "agent-v2", "text": prompt}),
                p("prompt", {"version": "synthetic-format-v2", "text": fewshot}),
                p("prompt", {"version": write, "text": extract_prompt}),
                p(
                    "policy",
                    {
                        "system": system,
                        "version": write,
                        "train_only": True,
                        **{
                            "traceevo": {"max_items": 3},
                            "expel": {"batch": BATCH},
                            "reasoningbank": {"max_items": RB_LIMIT, "overflow": "validate-all-keep-first"},
                        }[system],
                    },
                ),
                p(
                    "policy",
                    {
                        "version": "exact-cosine-v1",
                        "query": "public_goal",
                        "index_text": retrieval,
                        "filter": "scope,cutoff,case,observed",
                    },
                ),
                p("policy", {"version": rank, "top_k": DEMO_TOP_N if system == "expel" else cfg["top_k"]}),
                p(
                    "policy",
                    {
                        "version": "whole-item-character-budget-v1",
                        "memory_budget_chars": cfg["memory_budget_chars"],
                    },
                ),
                p("embedding_profile", cfg["embedding"]),
                p("policy", {"version": "train-binary-won-only-v1", "enabled": cfg["feedback_to_extractor"]}),
                p("model_profile", cfg["chat"]),
                p(
                    "policy",
                    {
                        "version": "one-command-v1",
                        "max_steps": cfg["max_steps"],
                        "environment_seed": cfg["environment_seed"],
                        "repeated_action": "not_early_stopped",
                        "model_seed": "not_sent",
                    },
                ),
            )
        ),
    )


def usage_from(events):
    requests = [x for x in events if x["event_type"] == "model_request"]
    responses = [x for x in events if x["event_type"] == "model_response"]
    errors = [x for x in events if x["event_type"] == "model_error"]
    result = {
        "attempts": len(requests),
        "logical_calls": len({x["logical_call_id"] for x in requests}),
        "retry_attempts": sum(x["attempt"] > 1 for x in requests),
        "response_count": len(responses),
        "error_count": len(errors),
        "unaccounted_attempts": len(
            {x["call_id"] for x in requests} - {x["call_id"] for x in responses + errors}
        ),
    }
    for k in ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens"):
        values = [x.get("usage", {}).get(k) for x in responses]
        known = [v for v in values if type(v) is int and v >= 0]
        result[k + "_known_sum"] = sum(known)
        result[k + "_known_responses"] = len(known)
        result[k] = sum(known) if len(known) == len(requests) else None
    result["billing_currency_cost"] = None
    return result


class EpisodeRunner:
    def __init__(self, a, store, task_model, embedder, cfg, policy_ref):
        self.a = a
        self.store = store
        self.model = task_model
        self.cfg = cfg
        self.pref = policy_ref
        self.policy = a.get(policy_ref)
        self.retriever = MemoryRetriever(
            store, embedder, self.policy["embedding_profile_ref"], cfg["embedding"]["dimensions"]
        )
        self.ranker = MemoryRanker(cfg["top_k"])
        self.delivery = MemoryDelivery(cfg["memory_budget_chars"])
        self.prompt = a.get(self.policy["agent_prompt_ref"])["text"]
        self.fewshot = a.get(self.policy["fewshot_ref"])["text"]
        self.system = cfg.get("system", "traceevo")
        writer = {
            "traceevo": ExperienceExtractor,
            "reasoningbank": ReasoningBankWriter,
            "expel": ExpeLWriter,
        }[self.system]
        if self.system != "traceevo":
            self.retriever = GoalRetriever(store, embedder, self.policy["embedding_profile_ref"])
            self.ranker = GoalRanker(cfg["top_k"])
        self.extractor = writer(
            a,
            task_model,
            a.get(self.policy["extraction_prompt_ref"])["text"],
            self.policy["extraction_prompt_ref"],
        )

    def run(
        self, env, row, task_index, bank_ref, *, phase, arm, run_id, attempt_dir, expected_initial_ref=None
    ):
        if phase not in ("smoke", "learn", "dev") or arm not in ("A", "B") or (phase != "dev" and arm != "B"):
            raise ValueError("invalid phase or arm")
        if row["split"] != ("valid_seen" if phase == "dev" else "train"):
            raise ValueError("incorrect split")
        if arm == "A" and self.store.open(bank_ref)["experience_refs"]:
            raise ValueError("A must use empty bank")
        binding = dict(
            system=self.system if arm == "B" else "no_memory",
            run_id=run_id,
            task_id=row["task_id"],
            attempt_id=new_id(),
            trajectory_id=new_id(),
            task_index=task_index,
            scope_id=self.store.scope,
            phase=phase,
            arm=arm,
            bank_snapshot_ref=bank_ref,
            policy_bundle_ref=self.pref,
        )
        ar = AgentTraceRecorder(Path(attempt_dir) / "agent.jsonl", binding, self.a)
        sr = SystemTraceRecorder(Path(attempt_dir) / "system.jsonl", binding, self.a)
        status = "environment_error"
        steps = 0
        score = None
        initial_ref = None
        task = None
        raw_ref = None
        feedback_ref = None
        after = bank_ref
        learning_status = "not_requested"
        batch = None
        ranked = None
        prepared = None
        delivered = []
        error = None
        learning_error = None
        try:
            ar.emit("start", status="running", model_profile_ref=self.policy["model_profile_ref"])
            desc, observation = env.reset()
            task = TaskInput(
                row["task_id"],
                task_index,
                self.store.scope,
                row["split"],
                desc,
                observation,
                row["dataset_revision"],
                row["case_fingerprint"],
            )
            initial_ref = self.a.put("initial_observation", {"observation": observation, "description": desc})
            ar.emit(
                "initial_observation",
                observation=observation,
                initial_state_ref=initial_ref,
                seed=self.cfg["environment_seed"],
                seed_applied=getattr(env, "seed_applied", None),
                state_coverage="public_only",
            )
            if expected_initial_ref is not None and initial_ref != expected_initial_ref:
                raise ValueError("paired initial observation mismatch")
            status = "retrieval_error"
            started = monotonic()
            offset = len(sr.events)
            batch = self.retriever.retrieve(task, bank_ref, sr, enabled=arm == "B")
            sr.stage(
                "retrieve",
                {"task": asdict(task), "bank_ref": bank_ref},
                batch,
                self.policy["retrieval_policy_ref"],
                elapsed_ms=round((monotonic() - started) * 1000, 2),
                cost=usage_from(sr.events[offset:]),
            )
            status = "rank_error"
            started = monotonic()
            ranked = self.ranker.rank(batch)
            sr.stage(
                "rank",
                batch,
                ranked,
                self.policy["ranking_policy_ref"],
                elapsed_ms=round((monotonic() - started) * 1000, 2),
                cost=usage_from([]),
            )
            status = "delivery_error"
            started = monotonic()
            prepared = self.delivery.prepare(task, ranked, self.prompt, self.fewshot)
            sr.stage(
                "prepare_delivery",
                ranked,
                prepared,
                self.policy["delivery_policy_ref"],
                elapsed_ms=round((monotonic() - started) * 1000, 2),
                cost=usage_from([]),
            )
            messages = prepared["messages"][:]
            for i in range(self.cfg["max_steps"]):
                status = "model_error"
                offset = len(ar.events)
                try:
                    action = self.model.chat(messages, "task", ar)
                finally:
                    # Verify delivery against the ACTUAL submitted request per HTTP attempt, not the planned prompt.
                    for event in ar.events[offset:]:
                        if event["event_type"] == "model_request":
                            actual = event["request"]["messages"]
                            ids = self.delivery.verify(actual, prepared)
                            confirmed = any(
                                e["event_type"] == "model_response" and e["call_id"] == event["call_id"]
                                for e in ar.events[offset:]
                            )
                            request_ref = self.a.put("model_request", event["request"])
                            receipt = dict(
                                call_id=event["call_id"],
                                request_event_id=event["event_id"],
                                D=ids,
                                request_ref=request_ref,
                                prepared_ids=prepared["prepared_ids"],
                                transport_status="response_received"
                                if confirmed
                                else "attempted_unconfirmed",
                                status="verified"
                                if ids == prepared["prepared_ids"] and actual[:2] == prepared["messages"]
                                else "mismatch",
                            )
                            sr.emit("actual_delivery", **receipt)
                            ar.emit("actual_delivery", **receipt)
                            if receipt["status"] != "verified":
                                raise ValueError("actual delivery mismatch")
                            if confirmed:
                                delivered.extend(x for x in ids if x not in delivered)
                # No hidden thoughts, action normalization, or repair calls.
                if (
                    not action.strip()
                    or "\n" in action.strip()
                    or action.strip().startswith(("```", "think:"))
                ):
                    ar.emit("invalid_output")
                    status = "invalid_action_output"
                    score = 0
                    break
                action = action.strip()
                status = "environment_error"
                ar.emit("action", action=action, step=i + 1)
                obs, done = env.step(action)
                steps += 1
                ar.emit("observation", observation=obs, done=done, step=steps)
                messages = messages + [
                    {"role": "assistant", "content": action},
                    {"role": "user", "content": obs},
                ]
                if done:
                    score = env.score()
                    status = (
                        "success"
                        if score == 1
                        else ("max_steps" if steps == self.cfg["max_steps"] else "environment_failure")
                    )
                    break
            else:
                score = env.score()
                status = "success" if score == 1 else "max_steps"
            if type(score) is not int or score not in (0, 1):
                raise ValueError("invalid environment score")
        except Exception as e:
            score = None
            error = str(e) if isinstance(e, ModelError) else type(e).__name__
            ar.emit("error", error_type=error, stage=status)
            sr.emit("stage_error", stage=status, error_type=error)
        finally:
            try:
                env.close()
            except Exception as e:
                ar.emit("close_error", error_type=type(e).__name__)
        # A binary score is only environment success or an explicitly counted failed agent output.
        feedback_ref = self.a.put(
            "feedback",
            {
                "trajectory_id": binding["trajectory_id"],
                "score": score,
                "status": status,
                "source": "environment_won_or_invalid_output",
                "visibility": "train_gate_only",
            },
        )
        ar.emit("terminal", status=status, steps=steps, score=score, feedback_ref=feedback_ref)
        agent_ref = ar.seal()
        if task is not None:
            raw_ref = TrajectoryCollector(self.a).collect(
                task, binding, agent_ref, {"status": status, "steps": steps}, feedback_ref, initial_ref
            )
            sr.stage("collect", {"agent_trace_ref": agent_ref}, {"raw_ref": raw_ref}, self.pref)
        if phase in ("smoke", "learn"):
            if raw_ref is not None and score is not None:
                try:
                    started = monotonic()
                    offset = len(sr.events)
                    try:
                        items, receipt = self.extractor.extract(
                            raw_ref, sr, self.cfg["feedback_to_extractor"]
                        )
                    except InvalidMemoryOutput as exc:
                        if not self.cfg.get("quarantine_invalid"):
                            raise
                        # Persist the rejected answer and the task score. Never commit an invalid batch.
                        learning_error = str(exc)
                        learning_status = "quarantined"
                        sr.emit(
                            "memory_output_quarantined",
                            reason=learning_error,
                            raw_ref=raw_ref,
                            bank_ref=bank_ref,
                            cost=usage_from(sr.events[offset:]),
                        )
                    else:
                        after, learning_status = self._write(
                            raw_ref, sr, bank_ref, binding["attempt_id"], items, receipt, started, offset
                        )
                except Exception as e:
                    after = bank_ref
                    learning_status = "error"
                    learning_error = (
                        str(e) if isinstance(e, (ModelError, InvalidMemoryOutput)) else type(e).__name__
                    )
                    sr.emit("stage_error", stage="extract_or_write", error_type=learning_error)
            else:
                learning_status = "skipped_unknown"
        else:
            sr.emit("write_disabled", bank_ref=bank_ref, status="frozen")
        memory_ref = record_memory_trace(
            self.store, binding, attempt_dir, after, batch, ranked, prepared, sr.events, score
        )
        sr.emit(
            "terminal",
            status=status,
            learning_status=learning_status,
            bank_after_ref=after,
            agent_trace_ref=agent_ref,
            raw_ref=raw_ref,
            memory_trace_ref=memory_ref,
        )
        sys_ref = sr.seal()
        return dict(
            binding,
            memory_trace_ref=memory_ref,
            task_type=row["task_type"],
            status=status,
            score=score,
            steps=steps,
            error_type=error,
            learning_error=learning_error,
            learning_status=learning_status,
            bank_after_ref=after,
            agent_trace_ref=agent_ref,
            system_trace_ref=sys_ref,
            raw_ref=raw_ref,
            initial_ref=initial_ref,
            B=[x["experience_id"] for x in batch["B"]] if batch else None,
            C=[x["experience_id"] for x in batch["C"]] if batch else None,
            R=[x["experience_id"] for x in ranked["R"]] if ranked else None,
            D=delivered,
            agent_cost=usage_from(ar.events),
            system_cost=usage_from(sr.events),
        )

    def _write(self, raw_ref, sr, bank_ref, attempt_id, items, receipt, started, offset):
        sr.stage(
            "extract",
            {"raw_ref": raw_ref},
            {"extraction_ref": receipt, "items": items},
            self.policy["extraction_prompt_ref"],
            elapsed_ms=round((monotonic() - started) * 1000, 2),
            cost=usage_from(sr.events[offset:]),
        )
        started = monotonic()
        after = self.store.commit(bank_ref, items, raw_ref, receipt, attempt_id)
        sr.stage(
            "write",
            {"parent_ref": bank_ref, "extraction_ref": receipt},
            {"after_ref": after, "experience_ids": [x["experience_id"] for x in items]},
            self.policy["write_policy_ref"],
            elapsed_ms=round((monotonic() - started) * 1000, 2),
            cost=usage_from([]),
        )
        return after, "written" if items else "no_items"
