"""Inspect mounted models and GPUs, construct vLLM commands, probe configured APIs."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import subprocess
from copy import deepcopy
from urllib.request import Request, urlopen
from urllib.parse import urlsplit


def discover_model(base_url, requested=None, api_key_env=None):
    """Resolve the model ID actually served, rather than guessing from a weight path."""
    base_url = base_url.rstrip("/")
    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError("Supply an HTTP API base URL, for example http://127.0.0.1:8000/v1")
    from .server_models import credential
    key = credential(dict(endpoint=base_url, **(dict(api_key_env=api_key_env) if api_key_env else {})))
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    with urlopen(Request(base_url + "/models", headers=headers), timeout=15) as response:
        data = json.load(response)
    models = data.get("data")
    if not isinstance(models, list) or not models or any(
        not isinstance(m, dict) or not isinstance(m.get("id"), str) or not m["id"].strip() for m in models
    ):
        raise ValueError("Model listing must contain nonempty model IDs")
    if requested:
        matches = [m for m in models if m["id"] == requested]
        if len(matches) != 1:
            raise ValueError(f"Requested model is not uniquely served: {requested}")
        selected = matches[0]
    elif len(models) == 1:
        selected = models[0]
    else:
        raise ValueError("Service exposes multiple models; specify --task-model or --strong-model")
    return dict(model=selected["id"], endpoint=base_url + "/chat/completions",
                max_model_len=selected.get("max_model_len"))


def configure_dual(template, task, strong, task_key_env=None, strong_key_env=None):
    config = deepcopy(template)
    for role in ("task", "trajectory_judge", "decision", "experience_writer"):
        service = task if role == "task" else strong
        key_env = task_key_env if role == "task" else strong_key_env
        config[role].update(model=service["model"], endpoint=service["endpoint"])
        if key_env:
            config[role]["api_key_env"] = key_env
        context = service.get("max_model_len")
        if context is not None and (type(context) is not int or context <= config[role]["max_tokens"]):
            raise ValueError(f"Service context is invalid or cannot fit the output budget: {role}")
    config.setdefault("deployment", {})["discovered_services"] = dict(task=task, strong=strong)
    return config


def configure_task(template, task, task_key_env=None):
    """Override only the task role; keep all other configured providers and budgets."""
    config = deepcopy(template)
    config["task"].update(model=task["model"], endpoint=task["endpoint"])
    if task_key_env:
        config["task"]["api_key_env"] = task_key_env
    context = task.get("max_model_len")
    if context is not None and (type(context) is not int or context <= config["task"]["max_tokens"]):
        raise ValueError("Task service context cannot fit its output budget")
    return config


def inspect_models(directory):
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"Model mount does not exist: {root}")
    records = []
    # Inspect metadata only. Never open or count individual weight tensors.
    for folder, dirs, files in os.walk(root, followlinks=False):
        if len(Path(folder).relative_to(root).parts) >= 5:
            dirs[:] = []
        if "config.json" not in files:
            continue
        path = Path(folder) / "config.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            text = data.get("text_config", data)
            records.append(dict(path=str(path.parent), name=data.get("_name_or_path"),
                model_type=data.get("model_type"), architectures=data.get("architectures"),
                hidden_layers=text.get("num_hidden_layers"), hidden_size=text.get("hidden_size"),
                quantization=data.get("quantization_config"),
                weight_dtype=data.get("dtype", data.get("torch_dtype"))))
        except (OSError, ValueError, AttributeError) as exc:
            records.append(dict(path=str(path), error=str(exc)))
    return records


def inventory(directory):
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free",
            "--format=csv,noheader"], capture_output=True, text=True, timeout=15, check=False)
        gpu = dict(status=result.returncode, output=result.stdout.strip(), error=result.stderr.strip())
    except (OSError, subprocess.TimeoutExpired) as exc:
        gpu = dict(error=str(exc))
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        version = None
    return dict(models=inspect_models(directory), gpu=gpu, vllm_version=version,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))


def serve_command(role, model_dir, tp, port, max_len=32768, tool_parser=None):
    path = Path(model_dir)
    data = json.loads((path / "config.json").read_text(encoding="utf-8"))
    kind = data.get("model_type", "")
    if tp < 1 or not 1 <= port <= 65535 or max_len < 1:
        raise ValueError("Invalid parallelism, port or context length")
    alias = {"task": "qwen-task", "strong": "harness-strong", "embedding": "bge-m3"}[role]
    command = ["vllm", "serve", str(path), "--served-model-name", alias,
               "--host", "127.0.0.1", "--port", str(port), "--tensor-parallel-size", str(tp),
               "--max-model-len", str(max_len), "--generation-config", "vllm"]
    if role == "task":
        if not kind.startswith("qwen"):
            raise ValueError("Task model is not identified as Qwen in config.json")
        if not tool_parser:
            if not kind.startswith("qwen3_5"):
                raise ValueError("Specify --tool-call-parser for this Qwen architecture and installed vLLM version")
            tool_parser = "qwen3_coder"
        command += ["--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--tool-call-parser", tool_parser]
    elif role == "embedding":
        command += ["--runner", "pooling"]
    return command


def check_services(config, task_mode="tools"):
    from .server_models import make_chat, make_embedder
    from .trajectory_quality import json_object
    if task_mode not in {"qa", "tools"}:
        raise ValueError("Task preflight mode must be qa or tools")
    results = []
    for role in ("task", "trajectory_judge", "decision", "experience_writer"):
        try:
            model = make_chat(config[role], role, 0)
            if role == "task" and task_mode == "qa":
                # LongMemEval does not expose task tools. Check the API surface
                # actually used, rather than requiring an unrelated tool parser.
                model.complete([dict(role="user", content="Reply with OK.")], max_tokens=32)
            elif role == "task":
                message = model.invoke(dict(messages=[dict(role="user", content="Call check_service with value 1.")],
                    tools=[dict(type="function", function=dict(name="check_service", description="Synthetic API test only",
                        parameters=dict(type="object", properties=dict(value=dict(type="integer")), required=["value"])))],
                    tool_choice="required"))
                calls = message.get("tool_calls", [])
                if not calls or calls[0]["function"]["name"] != "check_service":
                    raise ValueError("Task service did not return structured tool_calls")
                arguments = json_object(calls[0]["function"]["arguments"])
                if arguments.get("value") != 1:
                    raise ValueError("Task service returned incorrect tool arguments")
            else:
                output = model.complete([dict(role="user", content='Return only this JSON object: {"ok":true}')])
                if json_object(output).get("ok") is not True:
                    raise ValueError("Service did not return the requested JSON object")
            results.append(dict(role=role, status="ok", actual_model=model.calls[-1].get("actual_model")))
        except Exception as exc:
            results.append(dict(role=role, status="error", error=str(exc)))
    try:
        embedder = make_embedder(config.get("memory_embedding"))
        vectors = embedder.embed(["memory harness synthetic service probe"])
        results.append(dict(role="embedding", status="ok", dimensions=len(vectors[0])))
    except Exception as exc:
        results.append(dict(role="embedding", status="error", error=str(exc)))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("inspect")
    scan.add_argument("--models-dir", type=Path, default=Path("/mnt/models"))
    serve = commands.add_parser("serve")
    serve.add_argument("role", choices=("task", "strong", "embedding"))
    serve.add_argument("--model-dir", type=Path, required=True)
    serve.add_argument("--tensor-parallel-size", type=int, required=True)
    serve.add_argument("--port", type=int, required=True)
    serve.add_argument("--max-model-len", type=int, default=32768)
    serve.add_argument("--tool-call-parser")
    serve.add_argument("--dry-run", action="store_true")
    check = commands.add_parser("check")
    check.add_argument("--config", type=Path, required=True)
    check.add_argument("--task-mode", choices=("qa", "tools"), default="tools",
                       help="qa tests text generation; tools also requires structured tool calls")
    configure = commands.add_parser("configure")
    configure.add_argument("--template", type=Path)
    configure.add_argument("--task-only", action="store_true", help="Use local Qwen only; preserve the original cloud roles")
    configure.add_argument("--task-base-url", default="http://127.0.0.1:8000/v1")
    configure.add_argument("--strong-base-url", default="http://127.0.0.1:8001/v1")
    configure.add_argument("--task-model")
    configure.add_argument("--strong-model")
    configure.add_argument("--task-api-key-env")
    configure.add_argument("--strong-api-key-env")
    configure.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "inspect":
        print(json.dumps(inventory(args.models_dir), ensure_ascii=False, indent=2))
    elif args.command == "serve":
        command = serve_command(args.role, args.model_dir, args.tensor_parallel_size, args.port,
                                args.max_model_len, args.tool_call_parser)
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)
    elif args.command == "configure":
        from .records import publish_json
        task = discover_model(args.task_base_url, args.task_model, args.task_api_key_env)
        default_template = "offline-maintenance-qwen.json" if args.task_only else "offline-maintenance-h800-dual.json"
        template_path = args.template or Path(__file__).resolve().parents[1] / "assets" / default_template
        template = json.loads(template_path.read_text(encoding="utf-8"))
        if args.task_only:
            config = configure_task(template, task, args.task_api_key_env)
            services = dict(task=task)
        else:
            strong = discover_model(args.strong_base_url, args.strong_model, args.strong_api_key_env)
            config = configure_dual(template, task, strong, args.task_api_key_env, args.strong_api_key_env)
            services = config["deployment"]["discovered_services"]
        publish_json(args.out, config)
        print(json.dumps(dict(config=str(args.out), services=services), indent=2))
        if not args.task_only and strong.get("max_model_len") is not None and strong["max_model_len"] < 32768:
            print("Strong service context is below 32768 tokens; only run short smoke tasks until full trajectory inputs fit.")
    else:
        results = check_services(json.loads(args.config.read_text(encoding="utf-8")), task_mode=args.task_mode)
        print(json.dumps(results, ensure_ascii=False, indent=2))
        if any(r["status"] != "ok" for r in results):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
