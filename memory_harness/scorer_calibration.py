"""Export blind review sheets and compare independent human labels to a scorer audit.

This does not call models, tune thresholds, expose gold answers, or modify runs.
Human agreement is reported only for supplied labels; it is not task accuracy.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from .benchmark_native import bind, locked
from .maintenance_rescore import saved_episodes
from .qa_quality import CAUSES, DIMENSIONS, QA_PROFILES, judge_input, qa_input
from .records import ref
from .trajectory_quality import TrajectoryQualityScorer, repairable
from .trajectory_v3 import DIMENSIONS as V3_DIMENSIONS, PROFILE as V3, trajectory_input

AXES = ("objective_quality", *DIMENSIONS)


def export_review(audit, out):
    audit, out = Path(audit).resolve(), Path(out).resolve()
    registration = json.loads((audit / "registration.json").read_text())
    profile = registration.get("scorer_profile")
    if profile not in (*QA_PROFILES, V3):
        raise ValueError("Blind review requires a QA or trajectory-quality-v3 scorer audit")
    v3 = profile == V3
    axes = (*V3_DIMENSIONS, "overall_score") if v3 else AXES
    scorer = TrajectoryQualityScorer(None, profile=profile)
    if registration["rubric"] != scorer.version:
        raise ValueError("Use the scorer version that produced this audit to export its review rubric")
    original = Path(registration["root"]).resolve()
    if any(out == p or p in out.parents or out in p.parents for p in (audit, original)):
        raise ValueError("Blind review output must be separate from original data and scorer audit")
    records = saved_episodes(original, registration["limit"], registration.get("episode_id"))
    if ref(records) != registration["inputs_ref"]:
        raise ValueError("Source episodes changed after the audit")
    cases, labels = [], []
    for record in records:
        key = ref([record["seed"], record["ordinal"], record["episode_id"]])
        data = (trajectory_input(record["question"], record["trace"], record["snapshot"]) if v3 else
                judge_input(qa_input(record["question"], record["trace"], record["snapshot"])))
        cases.append(dict(id=key, input_ref=ref(data), input=data))
        label = dict(id=key, input_ref=ref(data), scores={name: None for name in axes},
                     repairable=None, notes="")
        if not v3:
            label["cause"] = None
        labels.append(label)
    instruction = (f"Annotate using {profile} rubric before opening model diagnoses. "
                   "Null means unobservable/not labeled; do not force lower ratings. ")
    if v3:
        instruction += "repairable here means low-quality candidate for operation review, not a proven memory defect. "
    with locked(out):
        bind(out / "manifest.json", dict(protocol="trajectory-blind-review-v3" if v3 else "qa-blind-review-v1", audit=str(audit),
            audit_ref=ref(registration), case_refs={c["id"]: c["input_ref"] for c in cases},
            instruction=instruction + "This selected sample is not an independent validation set."))
        # Sorting by opaque content IDs avoids displaying score-ranked or stream order.
        bind(out / "cases.json", sorted(cases, key=lambda c: c["id"]))
        bind(out / "labels-template.json", sorted(labels, key=lambda c: c["id"]))
        bind(out / "rubric.json", dict(profile=profile, rubric_ref=registration["rubric"], text=scorer.rubric))
    return dict(cases=len(cases), review_directory=str(out), model_predictions_included=False)


def compare(review, labels_path):
    review = Path(review)
    manifest = json.loads((review / "manifest.json").read_text())
    audit = Path(manifest["audit"])
    registration = json.loads((audit / "registration.json").read_text())
    if ref(registration) != manifest["audit_ref"]:
        raise ValueError("Audit changed after blind review export")
    v3 = registration.get("scorer_profile") == V3
    axis_names = (*V3_DIMENSIONS, "overall_score") if v3 else AXES
    labels = json.loads(Path(labels_path).read_text())
    if not isinstance(labels, list):
        raise ValueError("Labels must be a JSON array")
    seen, axes, causes, gate = set(), {name: [] for name in axis_names}, [], Counter()
    applicability = {name: Counter() for name in axis_names}
    judge_errors = Counter()
    for row in labels:
        key = row["id"]
        if key in seen or key not in manifest["case_refs"] or row.get("input_ref") != manifest["case_refs"][key]:
            raise ValueError("Duplicate, unknown or mismatched review case")
        seen.add(key)
        diagnosis = json.loads((audit / "diagnoses" / (key + ".json")).read_text())
        if diagnosis.get("input_ref") != row["input_ref"]:
            raise ValueError("Scorer prediction input differs from blind review")
        if diagnosis["status"] != "scored":
            judge_errors[diagnosis["status"]] += 1
        if set(row["scores"]) != set(axis_names):
            raise ValueError("Human score fields must match the scorer axes")
        for name, human in row["scores"].items():
            if human is not None and (type(human) is not int or human not in range(1, 5)):
                raise ValueError("Human scores must be integers 1..4 or null")
            if v3:
                predicted = (diagnosis.get("overall_score") if name == "overall_score"
                             else diagnosis.get("dimensions", {}).get(name))
            else:
                predicted = (diagnosis.get("objective_quality", {}) if name == "objective_quality"
                             else diagnosis.get("process", {}).get(name, {})).get("score")
            applicability[name][f"human_{'null' if human is None else 'scored'}_judge_{'null' if predicted is None else 'scored'}"] += 1
            if human is not None and predicted is not None:
                axes[name].append((human, predicted))
        cause = row.get("cause") if not v3 else None
        if cause is not None and cause not in CAUSES:
            raise ValueError("Unknown human cause label")
        if cause is not None:
            causes.append((cause, diagnosis.get("attribution", {}).get("cause")))
        eligible = row.get("repairable")
        if eligible is not None and type(eligible) is not bool:
            raise ValueError("Human repairability must be boolean or null")
        if eligible is not None:
            settings_path = Path(registration["root"]) / "registration.json"
            settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
            predicted = repairable(diagnosis, settings.get("threshold", .75), settings.get("objective_min", 3))
            gate[f"human_{'positive' if eligible else 'negative'}_judge_{'positive' if predicted else 'negative'}"] += 1
    def ratio(a, b):
        return a / b if b else None
    tp = gate["human_positive_judge_positive"]
    fp = gate["human_negative_judge_positive"]
    fn = gate["human_positive_judge_negative"]
    result = dict(protocol="trajectory-human-agreement-v3" if v3 else "qa-human-agreement-v1", exported_cases=len(manifest["case_refs"]),
        submitted_cases=len(labels), judge_errors=dict(judge_errors),
        axes={name: dict(paired_scores=len(pairs),
            exact_agreement=ratio(sum(a == b for a, b in pairs), len(pairs)),
            ordinal_mae=ratio(sum(abs(a - b) for a, b in pairs), len(pairs)),
            availability=dict(applicability[name])) for name, pairs in axes.items()},
        repairability=dict(human_truth_by_judge_decision=dict(gate), precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn)),
        limitations=["Null human scores combine not-applicable and not-labeled; inspect availability before interpreting agreement.",
                     "Semantic entailment and causal attribution still require independent human review.",
                     "This audit is diagnostic; freeze the rubric before a separate held-out validation and new experiment."])
    if not v3:
        result["cause"] = dict(labeled=len(causes), exact_agreement=ratio(sum(a == b for a, b in causes), len(causes)))
    else:
        result["limitations"][1] = "Low quality does not establish a memory cause or an effective edit; operation review and controlled replay remain separate."
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("--audit", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    report = sub.add_parser("report")
    report.add_argument("--review", type=Path, required=True)
    report.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args(argv)
    result = export_review(args.audit, args.out) if args.command == "export" else compare(args.review, args.labels)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
