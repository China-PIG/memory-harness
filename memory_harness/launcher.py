"""Select systems, run them sequentially, and summarize the native pipeline reports."""

import argparse
from copy import copy
from datetime import datetime
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

from memory_system import SYSTEMS
from .cli import (
    SUCCESS_STATES,
    build_parser,
    execute,
    read_key,
    report_status,
    validate_args,
)
from .records import publish_json


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "runs" / "local"


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["offline"]:
        from .offline import main as offline_main
        return offline_main(arguments[1:])
    parser = build_parser(batch=True)
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.epilog = """示例
  ./run.sh
  ./run.sh pipeline --system memagent
  ./run.sh stage-replay --from-report runs/review-001/reasoningbank.json

在线调用优先读取 MAAS_API_KEY，其次读取 macOS 钥匙串，交互终端也可隐藏输入一次。"""
    args = parser.parse_args(argv)
    original = None
    if args.from_report:
        try:
            original = json.loads(args.from_report.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            parser.error(f"无法读取报告 {args.from_report}：{error}")
        if not isinstance(original, dict) or original.get("system") not in tuple(
            SYSTEMS
        ):
            parser.error("报告中缺少已注册的记忆系统")
        if args.system is not None and args.system != original["system"]:
            parser.error("--system 必须与 --from-report 中的系统一致")
        args.system = original["system"]

    validate_args(parser, args)
    systems = list(SYSTEMS) if args.system in (None, "all") else [args.system]
    if args.output and len(systems) != 1:
        parser.error("批量运行请使用 --output-dir；--output 需要指定单个系统")

    if args.output:
        paths = [args.output]
    else:
        parent = args.output_dir or DEFAULT_OUTPUT_DIR
        try:
            parent.mkdir(parents=True, exist_ok=True)
            batch_dir = Path(
                mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"), dir=parent)
            )
        except OSError as error:
            parser.error(f"无法创建报告目录 {parent}：{error}")
        paths = [batch_dir / f"{system}.json" for system in systems]
        print(f"报告目录  {batch_dir}", flush=True)

    key = None
    attempted = False

    def credential():
        nonlocal key, attempted
        if not attempted:
            attempted = True
            key = read_key()
        if not key:
            raise ValueError("请设置 MAAS_API_KEY，或在交互终端输入密钥")
        return key

    rows = []
    failed = False
    for i, (system, path) in enumerate(zip(systems, paths, strict=True), start=1):
        print(f"[{i}/{len(systems)}] {system}  {args.entry}", flush=True)
        request = copy(args)
        request.system, request.output = system, path
        report = execute(request, credential_provider=credential, original=original)
        state = report_status(report)
        post = report.get("post_retrieval", {})
        decision = post.get("decision_record", {}).get("decision", "—")
        scores = (post.get("task_feedback") or {}).get("scores")
        if "reports" in post:
            decision, scores = post["mode"], post["repeat_variation"]
        report_path = str(path)
        try:
            publish_json(path, report)
        except OSError as error:
            print(f"{system} 写入报告失败  {error}", file=sys.stderr)
            state, report_path = "report_error", "—"
        if state not in SUCCESS_STATES:
            failed = True
            message = (
                report.get("error")
                or post.get("error")
                or report.get("stage_replay", {}).get("error")
            )
            if message:
                print(f"{system}  {message}", file=sys.stderr)
        rows.append(
            (
                system,
                state,
                decision,
                json.dumps(scores) if scores is not None else "—",
                report_path,
            )
        )

    print("\n系统\t状态\t决策\t任务得分\t报告")
    for row in rows:
        print(*row, sep="\t")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
