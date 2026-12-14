# TraceEvo-Base v0.1 architecture and data contract

## Boundary and source evidence

References (read-only audit and this implementation's interface verification):
- Memory Harness RB `c65e5e456f636733cad0505e89a3310da233d119`, EX `359716a67bf34fd4cef07a455e722b46353cd0f3`: `agents.py`, `records.py`, `context.py`, `maintenance_memory.py`, `memory_system/reasoningbank/retrieval.py`; EX `server_models.py` and `assets/offline-maintenance-expel-deepseek.json` bind original DeepSeek ID and V2 request behavior. The ALFWorld comparison reuses the matching memory_system modules in this checkout. See [the comparison guide](ALFWORLD.md) for the baseline adapters.
- Official ALFWorld `aaba6870f86c5be6a08a491f32a50b906227bc3e`, `alfworld/agents/environment/alfred_tw_env.py`, `configs/base_config.yaml`, `scripts/alfworld-download`, `requirements.txt`. Adapter follows official wrapper and Gym APIs, no expert wrapper; dataset paths from official config. https://github.com/alfworld/alfworld/tree/aaba6870f86c5be6a08a491f32a50b906227bc3e
- ExpeL `e41ec9a24823e7b560c561ab191441b56d9bcefc`, `configs/benchmark/alfworld.yaml`, `envs/alfworld/alfworld.py`, `prompts/alfworld.py`: reference max_steps 20, num_fewshots 2, `won` signal. We use original synthetic command examples rather than copying traces, no repeated-action early termination, no native reflection. Not an ExpeL reproduction. https://github.com/LeapLabTHU/ExpeL/tree/e41ec9a24823e7b560c561ab191441b56d9bcefc
- Huawei MaaS V2: https://support.huaweicloud.com/model-call-maas/model-call-019.html ; model list https://support.huaweicloud.com/intl/en-us/model-list-maas/model_list_0001.html ; actual account/region availability and exact response ID not verified.

## Modules and flow

| Component | Implementation | Boundary |
|---|---|---|
| Trajectory Collector | `core.TrajectoryCollector` | Seal normalized observable events, bind agent trace and feedback refs |
| Experience Extractor | `memory.ExperienceExtractor` | Allowlisted learning view, no standard answers, strict JSON and source event validation |
| Memory Store | `core.MemoryStore`, `Artifacts` | Immutable JSON, per-experience items, append-only bank manifest and parent |
| Memory Retriever | `memory.MemoryRetriever` | Scope, cutoff, case and evidence filters before embedding |
| Memory Ranker | `memory.MemoryRanker` | Sort by cosine desc, tie ID asc, top-k selection |
| Memory Delivery | `memory.MemoryDelivery` | Whole-item character budget; explicit dropped IDs and character spans |
| Agent Trace Recorder | `core.AgentTraceRecorder` | Actual HTTP request body without auth headers, response content excluding provider reasoning_content, actions, observations, outcome, usage |
| System Trace Recorder | `core.SystemTraceRecorder` | Stage input/output refs, policies, costs, write receipts, D per request |
| Snapshot / PolicyBundle | `core.MemorySnapshot`, `core.PolicyBundle`, `runner.make_policy` | Separate content-addressed bank and policy manifests |
| Benchmark / model | `alfworld_adapter.ALFWorldAdapter`, `models.MaaSClient` | Lazy benchmark imports, visible reset and step only; model HTTP abstraction |
| Orchestration | `runner.EpisodeRunner`, `cli.run_phase` | Fixed scopes/manifest/schedule, frozen evaluation, task boundary recovery |

Task public reset → read snapshot B → eligible exact cosine C → rank/top-k R → whole-item prepared delivery → model request with verified spans D → action/observation → terminal status → immutable raw → authorized learning view → experience candidates → validation/append-only commit → next task. A uses empty bank and identical base template. Dev does not call extractor/commit. Actual D per HTTP attempt is distinct from response-confirmed delivered union in result; attempted/unconfirmed requests cannot prove remote receipt. Evidence of delivery does not prove usage.

## Data contract

All artifacts are canonical UTF-8 JSON, SHA256 references `kind/<hex>`, stored as `<root>/<kind>/<hex>.json`; hashes validated on get. Atomic exclusive publish with fsync, existing identical value is idempotent. Trace JSONL appended synchronously with exclusive creation. Not an adversarial tamper-proof database or remote filesystem transaction manager. Final run receipt advances the logical head; orphan versions remain audit artifacts, never become new head automatically.

**RawTrajectory** (serialized dict): run_id, task_id, attempt_id, trajectory_id, scope_id, task_index, phase, arm, bank_snapshot_ref, policy_bundle_ref, schema_version, task `{task_id,task_index,scope_id,split,description,observation,dataset_revision,case_fingerprint}`, initial_state_ref (public observation only), events `[sequence,event_type,observation/action/done/status/steps/error_type]`, outcome `{status,steps}`, feedback_ref, agent_trace_ref. Full actual requests/response, model cost and exact agent events remain in the bound Agent Trace. Raw not mutated when additional scores/experiences created. Interrupted process may have only partial JSONL; not a complete raw trajectory.

**ExperienceItem** (serialized dict): experience_id (hash of source raw ref, candidate index, fields), version=1, schema_version, title, applicable_conditions, strategy, failure_warnings, source_trajectory_ids, source_refs, source_event_sequences, source_task_id, source_case_fingerprint, evidence_status (observed/hypothesis), extraction_prompt_ref, extraction_response_ref, created_task_index, available_from_task_index, scope_id, parent_version_ref=null. One item independently indexed; only observed eligible for retrieval. Event anchors checked for existence, not semantic entailment; actual semantic hallucination/answer leakage still needs manual case audit. No optimization or deletion implemented.

**MemorySnapshot**: scope_id, generation, parent_ref, ordered experience_refs, commit_id. Old banks readable; evaluation uses frozen ref. **PolicyBundle**: refs to separate agent prompt, fewshot, extraction prompt, write/retrieval/rank/delivery/feedback/execution policies, model and embedding profiles. Immutable content identity and actual config/environment/code commit in registration. Hash tie order deterministic within snapshot, not across runs (attempt IDs differ).

**Agent/System Trace**: shared task/attempt/trajectory/run/scope/bank/policy IDs; separate trace_id; sequence, event_id, timestamp_ns, event_type. Agent events: start, initial_observation, model_request, model_response/model_error, actual_delivery, action, observation, terminal, errors. Request body excludes credentials; provider reasoning content not recorded. System events: embedding_cache, model call records, stage input/output refs and policy refs, extraction_input, actual_delivery, write_disabled, errors, terminal. `model_request` precedes network invocation, `model_response` confirms response; request hash in delivery links exact actual content, not intended prompt. Stage timing/cost logged on successful retrieval/rank/delivery/extraction/write; failed calls remain in trace even when stage output absent. Model errors/unknown scores are not silently converted to failure or used for learning.

B = all IDs in bound bank (A has empty bank), C = all legal scored candidates with exact cosine (not already top-k), R = top-k after rank, D = response-confirmed experience IDs in actual requests. `prepare_delivery` logs exact spans/omitted items, actual delivery traces store per-request refs. Invariant D ⊆ R ⊆ C ⊆ B. Evaluation does not infer agent use or causal effect. Embedding cache is scope+profile+text-hash bound and integrity checked, persisted per run, not a model identity guarantee; provider revisions/alias behavior require real check. No semantic dedup or threshold.
