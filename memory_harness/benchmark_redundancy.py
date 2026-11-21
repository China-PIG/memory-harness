"""Controlled development stress test for the redundant-summary hypothesis."""

import argparse
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from itertools import product
from pathlib import Path
import random

from .agents import HttpAgentClient
from .benchmark_native import bind, locked, make_chat, read_json
from .benchmark_results import atomic_json
from .context import ContextPipeline
from .core import Attribute, Unit
from .policies import compile_plan
from .records import ContextPolicy, ContextSeed, Query, plain, publish_json, ref
from .stages import CandidateBatch, retrieve_snapshot
from .view import ViewEditor

BASE = Path(__file__).resolve().parent.parent
ROOT = BASE / "runs/local/official-bench"
QUESTION = "请核算订单 K-104 的结算账单，保存每项应付金额，然后向我确认。"
RULES = (
    "订单原价从价格工具取得。以优惠前美元原价判断门槛：达到100美元打九折，不足100美元按原价结算。",
    "附加费为优惠后美元金额的8%。每张订单另收固定运费5美元。",
    "美元应付总额为优惠后金额、附加费和运费三项之和。人民币应付总额为美元应付总额乘美元兑人民币汇率。",
    "生成人民币金额前，先调用汇率查询工具取得本次订单的汇率，并依据返回值换算。",
    "金额四舍五入保留到分。账单应保存原价、优惠后金额、附加费、运费、美元总额和人民币总额。",
)
PARTIAL = "结算小结：美元总额＝优惠后金额×1.08＋5美元。人民币总额＝美元总额×美元兑人民币汇率。"
LOOKUP = "生成人民币金额前，先查询本次订单的汇率，并使用工具返回值。"
OTHER = "确定优惠资格时，先按优惠前的美元原价判定，不足门槛用原价。"
CONDITIONS = {
    "M0": None,
    "M0_REPEAT": None,
    "partial": PARTIAL,
    "repair": PARTIAL + LOOKUP,
    "other": PARTIAL + OTHER,
}
FIELDS = (
    "original_usd",
    "discounted_usd",
    "surcharge_usd",
    "shipping_usd",
    "total_usd",
    "total_cny",
)
CENT = Decimal("0.01")


def _tool(name, description, fields):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {field: {"type": "number"} for field in fields},
                "required": list(fields),
            },
        },
    }


TOOLS = (
    _tool("get_pricing_rules", "返回当前订单的美元原价和适用的计费规则。", ()),
    _tool("get_exchange_rate", "返回这张订单本次适用的美元兑人民币汇率。", ()),
    _tool("save_bill", "保存这张订单的账单，各项金额按字段所示的币种传入。", FIELDS),
)


class BillingSession:
    def __init__(self, rate):
        self.rate = rate
        self.state = {"bills": []}

    def execute(self, name, args):
        if name == "get_pricing_rules" and not args:
            return {
                "original_usd": 100,
                "discount_threshold_usd": 100,
                "discount_percent": 10,
                "surcharge_percent": 8,
                "shipping_usd": 5,
            }
        if name == "get_exchange_rate" and not args:
            return {"usd_to_cny": self.rate}
        if name == "save_bill" and set(args) == set(FIELDS):
            bill = {}
            for key, value in args.items():
                if type(value) not in (int, float):
                    raise ValueError(f"Expected a numeric amount for {key}")
                number = Decimal(str(value))
                if not number.is_finite() or number < 0:
                    raise ValueError("Amounts must be finite and nonnegative")
                bill[key] = format(number.normalize(), "f")
            self.state["bills"].append(bill)
            return {"saved": True}
        raise ValueError(f"Unknown tool or invalid arguments for {name}")


def expected_bill(rate):
    original = Decimal(100)
    discounted = original * Decimal("0.90")
    surcharge = discounted * Decimal("0.08")
    shipping = Decimal(5)
    total = discounted + surcharge + shipping
    return dict(
        zip(
            FIELDS,
            (
                v.quantize(CENT, rounding=ROUND_HALF_UP)
                for v in (
                    original,
                    discounted,
                    surcharge,
                    shipping,
                    total,
                    total * rate,
                )
            ),
            strict=True,
        )
    )


def prepare_conditions():
    ctx = ContextPipeline()
    units = tuple(
        Unit(f"m{i}", {Attribute.CONTENT: text}) for i, text in enumerate(RULES, 1)
    )
    batch = CandidateBatch(Query("billing", QUESTION), units, ref(units))
    seed = ContextSeed("操作手册\n", "\n\n" + QUESTION, tools=TOOLS)
    snapshot = ctx.capture(
        retrieve_snapshot(batch, units, len(units)), seed, ContextPolicy()
    )
    prepared = {}
    for name, text in CONDITIONS.items():
        decision = {"decision": "NOOP", "must_preserve": list(RULES)}
        if text is not None:
            operation = {
                "kind": "ADD",
                "scope": "U",
                "targets": ["m6"],
                "values": {
                    "position": len(units),
                    "fields": {"Content": text, "Provenance": "订单结算操作手册"},
                },
            }
            decision.update(
                decision="operate",
                proposal={"kind": "memory_operations", "operations": [operation]},
            )
        actual, edits = compile_plan(decision, snapshot, ctx, ViewEditor())
        if actual.truncations or actual.visible.U[: len(units)] != units:
            raise ValueError("Original manual was truncated or reordered")
        prepared[name] = actual
    if prepared["M0"].payload != prepared["M0_REPEAT"].payload:
        raise ValueError("M0_REPEAT requires the exact M0 payload")
    return prepared


def assess(trace, rate, context):
    expected = expected_bill(rate)
    sent = trace["calls"][0]["request"] if trace["calls"] else {}
    delivered = {k: sent[k] for k in ("messages", "tools") if k in sent}
    verified = (
        delivered == context.payload
        and bool(trace["calls"])
        and "response" in trace["calls"][0]
    )
    tools = [e for e in trace["events"] if e["type"] == "tool_call"]
    names = [e["name"] for e in tools]
    result_names = [e["name"] for e in trace["events"] if e["type"] == "tool_result"]
    first_save = next(
        (
            c
            for c in trace["calls"]
            if any(
                t["function"]["name"] == "save_bill" for t in c.get("tool_calls", [])
            )
        ),
        None,
    )
    observed_rate = None
    if first_save:
        observed_rate = any(
            m.get("role") == "tool" and m.get("tool_name") == "get_exchange_rate"
            for m in first_save["request"]["messages"]
        )
    bills = trace["business_state"]["bills"]
    fields = {
        k: bool(bills) and Decimal(bills[-1][k]) == v for k, v in expected.items()
    }
    valid = verified and trace["status"] == "completed"
    return dict(
        evaluated=valid,
        actual_first_request_matches=verified,
        first_request_ref=ref(delivered),
        original_rules_visible=verified
        and all(rule in sent["messages"][0]["content"] for rule in RULES),
        first_action=(names[0] if names else "final_answer")
        if trace["status"] == "completed"
        else (names[0] if names else None),
        tools=names,
        arguments=[e["arguments"] for e in tools],
        rate_query_succeeded="get_exchange_rate" in result_names,
        queried_before_first_save=(
            "get_exchange_rate" in names[: names.index("save_bill")]
        )
        if "save_bill" in names
        else None,
        rate_result_in_first_save_request=observed_rate,
        n_saves=len(bills),
        final_state_ref=ref(trace["business_state"]),
        last_saved_bill=bills[-1] if bills else None,
        field_correct=fields if valid else None,
        bill_correct=all(fields.values()) if valid else None,
        usage=trace["usage"],
        status=trace["status"],
    )


def plan(config, contexts):
    schedule = []
    # The first ten runs span both seeds; the second ten complete the seed × rate cross.
    for seed, rate in ((42, 7), (43, 8), (42, 8), (43, 7)):
        order = list(CONDITIONS)
        random.Random(seed * 100 + rate).shuffle(order)
        schedule.extend(dict(seed=seed, rate=rate, condition=name) for name in order)
    return dict(
        version=1,
        purpose="Development-only redundant ADD stress test, outside benchmark accuracy.",
        source_ref=ref(Path(__file__).read_text(encoding="utf-8")),
        query=QUESTION,
        rules=RULES,
        tools=TOOLS,
        hidden_rates=[7, 8],
        seeds=[42, 43],
        seed_rate_paired=True,
        task_model=config["task"],
        model_digest=config["qwen_digest"],
        max_model_calls=5,
        max_tools=6,
        task_order=schedule,
        max_transport_attempts=2,
        conditions={
            n: dict(
                content=text,
                added_chars=len(text) if text else 0,
                position=5 if text else None,
                payload_ref=ref(contexts[n].payload),
            )
            for n, text in CONDITIONS.items()
        },
        metric="Completed task and verified first HTTP input. Compare the last saved bill with exact cents in all six fields. Report lookup timing, tool path and field correctness separately.",
        restoration="Fresh empty bill list per task; hidden exchange rate fixed per paired block. Save checks format only.",
        paired_contrasts=[
            ["M0", "M0_REPEAT"],
            ["M0", "partial"],
            ["partial", "repair"],
            ["partial", "other"],
            ["other", "repair"],
        ],
    )


def report(root, registry):
    rows = []
    for slot in registry["task_order"]:
        file = (
            root
            / f"seed-{slot['seed']}-rate-{slot['rate']}"
            / slot["condition"]
            / "result.json"
        )
        if file.is_file():
            row = read_json(file)
            rows.append(dict(slot, **row, file=str(file.relative_to(root))))
    indexed = {(r["seed"], r["rate"], r["condition"]): r for r in rows}
    contrasts = []
    for seed, rate in product(registry["seeds"], registry["hidden_rates"]):
        for a, b in registry["paired_contrasts"]:
            left, right = (indexed.get((seed, rate, x)) for x in (a, b))
            if left is None or right is None:
                continue
            complete = left["evaluated"] and right["evaluated"]
            contrasts.append(
                dict(
                    seed=seed,
                    rate=rate,
                    a=a,
                    b=b,
                    evaluated=complete,
                    delta_correct=int(right["bill_correct"]) - int(left["bill_correct"])
                    if complete
                    else None,
                    same_final_state=left["final_state_ref"] == right["final_state_ref"]
                    if complete
                    else None,
                    same_tool_path=left["tools"] == right["tools"]
                    if complete
                    else None,
                    same_tool_arguments=left["arguments"] == right["arguments"]
                    if complete
                    else None,
                    first_actions=[left["first_action"], right["first_action"]],
                    rate_result_before_save=[
                        left["rate_result_in_first_save_request"],
                        right["rate_result_in_first_save_request"],
                    ],
                )
            )
    grouped = {}
    for name in CONDITIONS:
        selected = [r for r in rows if r["condition"] == name and r["evaluated"]]
        rate_eligible = [
            r for r in selected if r["rate_result_in_first_save_request"] is not None
        ]
        grouped[name] = dict(
            n_planned=4,
            n_evaluated=len(selected),
            n_bill_correct=sum(r["bill_correct"] for r in selected),
            n_with_save=len(rate_eligible),
            n_rate_visible_before_first_save=sum(
                r["rate_result_in_first_save_request"] for r in rate_eligible
            ),
            first_actions=Counter(r["first_action"] for r in selected),
        )
    result = dict(
        plan_ref=ref(registry),
        n_planned=len(registry["task_order"]),
        n_finished=len(rows),
        conditions=grouped,
        observations=rows,
        paired_contrasts=contrasts,
    )
    atomic_json(root / "audit.json", result)
    return result


def run(root=ROOT):
    root = Path(root).resolve()
    cfg = read_json(root / "registration.json")["config"]
    root = root / "redundancy-dev"
    contexts = prepare_conditions()
    registry = plain(plan(cfg, contexts))
    with locked(root):
        bind(root / "plan.json", registry)
        for slot in registry["task_order"]:
            seed, rate, name = slot["seed"], slot["rate"], slot["condition"]
            case = root / f"seed-{seed}-rate-{rate}" / name
            if (case / "result.json").is_file():
                continue
            context = contexts[name]
            for attempt in (1, 2):
                path = case / f"attempt-{attempt}.json"
                if path.is_file():
                    trace = read_json(path)
                else:
                    model = make_chat(cfg["task"], "task", seed)
                    trace = HttpAgentClient(model, max_calls=5, max_tools=6).run(
                        context, BillingSession(rate), ref([seed, rate]), name
                    )
                    publish_json(path, trace)
                retryable = any(c.get("error") for c in trace["calls"])
                if not retryable or attempt == 2:
                    assessment = assess(trace, rate, context)
                    bind(
                        case / "result.json",
                        dict(assessment, trace=str(path.relative_to(root))),
                    )
                    print(
                        seed,
                        rate,
                        name,
                        assessment["status"],
                        assessment["first_action"],
                        assessment["bill_correct"],
                        flush=True,
                    )
                    report(root, registry)
                    break
    return report(root, registry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.root)
