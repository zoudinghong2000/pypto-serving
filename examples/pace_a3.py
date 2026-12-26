# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check a local A3 installation, or run a dedicated, single-node workflow test.

check never launches workers. smoke and compare use all 16 selected devices.
Run from an environment with the A3 build of PyPTO, simpler and the W8A8 checkpoint.
"""

import argparse
import http.client
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
KERNEL = Path("models/deepseek_v4_1_flash_w8a8/config.py")


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "smoke", "compare"))
    parser.add_argument("--model", default=os.getenv("MODEL_DIR"), type=Path, help="local checkpoint or MODEL_DIR")
    parser.add_argument("--devices", default=os.getenv("TASK_DEVICE") or ",".join(map(str, range(16))))
    parser.add_argument("--config-only", action="store_true", help="check model metadata and CLI only")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--startup-timeout", type=float, default=1800)
    parser.add_argument("--output-dir", type=Path, help="new result directory (default: timestamped)")
    parser.add_argument("--max-num-seqs", type=int, default=16, help="total slots for V4.1 A3 mixed serving")
    parser.add_argument("--kv-offload-bytes", type=int, default=0, help="instance-wide host cache capacity")
    parser.add_argument("--kv-admission-budget-tokens", type=int, default=0)
    parser.add_argument("--lazy-min-offload-tokens", type=int, default=0)
    parser.add_argument("--lazy-min-restore-gain-tokens", type=int, default=0)
    parser.add_argument("--pace-max-stores", type=int, default=0)
    parser.add_argument("--pace-diagnostics", action="store_true")
    parser.add_argument("--programs", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--prefix-words", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=180, help="client socket timeout in seconds")
    parser.add_argument("--root-interval", type=float, default=None, help="PACE only, smoke defaults to 4, compare to 0")
    args = parser.parse_args(argv)
    if not args.model:
        parser.error("set MODEL_DIR or provide --model")
    args.model = args.model.expanduser().resolve()
    if args.config_only and args.action != "check":
        parser.error("--config-only requires check")
    ids = args.devices.split(",")
    if len(ids) != 16 or not all(i.isdecimal() for i in ids) or len(set(map(int, ids))) != 16:
        parser.error("expected 16 distinct, comma-separated device IDs")
    if args.root_interval is None:
        args.root_interval = 4 if args.action == "smoke" else 0
    if (min(args.programs, args.concurrency, args.max_tokens) < 1 or args.prefix_words < 0
            or not 0 < args.port <= 65535 or not 0 <= args.root_interval < args.timeout < math.inf
            or not 0 < args.startup_timeout < math.inf):
        parser.error("invalid workload, port or timeout")
    tuning = (args.lazy_min_offload_tokens, args.lazy_min_restore_gain_tokens, args.pace_max_stores)
    if any(tuning) and not args.kv_offload_bytes:
        parser.error("host cache tuning requires --kv-offload-bytes")
    return args


def environment():
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    env["PYPTO_LIB_ROOT"] = str(Path(env.get("PYPTO_LIB_ROOT") or ROOT / "pypto-lib").expanduser().resolve())
    env.pop("BENCH_ENGINE_TOKEN", None)
    return env


def server_command(args, policy):
    cmd = [sys.executable, "-u", "-m", "pypto_serving.cli.main", "--model", str(args.model),
           "--platform", "a2a3", "--devices", args.devices, "--tp", "4", "--dp", "4", "--ep", "16",
           "--max-model-len", "8192", "--max-num-seqs", str(args.max_num_seqs), "--max-num-batched-tokens", "4096",
           "--block-size", "128", "--enable-prefix-caching", "--enable-dplb", "--async-scheduling",
           "--kv-offload-bytes", str(args.kv_offload_bytes), "--scheduler-policy", policy,
           "--host", HOST, "--port", str(args.port), "--show-startup-logs"]
    if policy == "pace":
        cmd += ["--max-queued-requests", "0", "--queue-timeout-s", "0", "--execution-timeout-s", "0",
                "--kv-admission-budget-tokens", str(args.kv_admission_budget_tokens),
                "--lazy-min-offload-tokens", str(args.lazy_min_offload_tokens),
                "--lazy-min-restore-gain-tokens", str(args.lazy_min_restore_gain_tokens),
                "--pace-max-stores", str(args.pace_max_stores)]
        if args.pace_diagnostics:
            cmd.append("--pace-diagnostics")
    return cmd


def check_config(cmd, env, policy):
    result = subprocess.run([*cmd, "--check-config"], cwd=ROOT, env=env, check=True,
                            stdout=subprocess.PIPE, text=True)
    config = json.loads(result.stdout.strip().splitlines()[-1])
    groups = config["groups"]
    if (config["worker_started"] or config["scheduler_policy"] != policy
            or config["executor"] != "PyptoDeepSeekV41A3Executor" or config["num_speculative_tokens"]
            or not all(config[key] for key in ("async_scheduling", "prefix_cache", "dplb"))
            or any(groups[g]["partitions"] != 4 or groups[g]["tokens_per_page"] != size
                   for g, size in (("c1a", 128), ("c2a", 256), ("window", 128)))):
        raise RuntimeError(f"unexpected A3 configuration: {config}")
    print(json.dumps(config, sort_keys=True), flush=True)
    return config


def check_files(model, env):
    index = model / "quant_model_weights.safetensors.index.json"
    shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    if not shards:
        raise ValueError(f"empty weight_map in {index}")
    required = [Path(env["PYPTO_LIB_ROOT"]) / KERNEL, model / "quant_model_description.json",
                model / "optional/quarot.safetensors", *(model / item for item in sorted(shards))]
    if not any((model / item).is_file() for item in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")):
        raise FileNotFoundError(f"missing tokenizer files in {model}")
    missing = [str(p) for p in required if not p.is_file() or not p.stat().st_size]
    if missing:
        raise FileNotFoundError(f"missing or empty files ({len(missing)}): {missing[:5]}")
    modules = ("torch", "pypto", "_task_interface", "simpler", "uvicorn", "fastapi", "transformers",
               "safetensors", "numpy", "pydantic", "prometheus_client", "msgspec", "httpx")
    absent = [m for m in modules if find_spec(m) is None]
    if absent:
        raise RuntimeError(f"missing Python modules: {', '.join(absent)}")
    print(f"Located {len(shards)} shards, tokenizer files, kernel source and runtime modules. "
          "No worker, device, weight payload or driver checks performed.", flush=True)


def check_port(port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((HOST, port))


def wait_for_service(process, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited during startup (code {process.returncode})")
        conn = http.client.HTTPConnection(HOST, port, timeout=2)
        try:
            conn.request("GET", "/health")
            response = conn.getresponse()
            if response.status == 200 and json.load(response).get("status") == "ok":
                return
        except (OSError, ValueError, http.client.HTTPException):
            pass
        finally:
            conn.close()
        time.sleep(1)
    raise TimeoutError("server readiness timed out")


def stop_service(process):
    # Always wait for our own process group, including any surviving workers.
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            pass
    for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline:
                process.poll()
                os.killpg(process.pid, 0)
                time.sleep(0.2)
        except ProcessLookupError:
            process.wait(timeout=5)
            return
    raise RuntimeError(f"process group {process.pid} did not exit, refusing to launch another server")


def run_policy(args, policy, cmd, env, folder):
    check_port(args.port)
    env = env.copy()
    if policy == "pace":
        env["BENCH_ENGINE_TOKEN"] = secrets.token_urlsafe(32)
    output = folder / f"{policy}.json"
    client = [sys.executable, str(ROOT / "examples/pace_a3_client.py"), "--base-url", f"http://{HOST}:{args.port}",
              "--policy", policy, "--programs", str(args.programs), "--concurrency", str(args.concurrency),
              "--prefix-words", str(args.prefix_words), "--max-tokens", str(args.max_tokens),
              "--timeout", str(args.timeout), "--root-interval", str(args.root_interval if policy == "pace" else 0),
              "--output", str(output)]
    if policy == "pace":
        client += ["--snapshot", str(folder / "controller.json")]
    log = folder / f"{policy}.log"
    print(f"Starting {policy}, server log at {log}", flush=True)
    with log.open("x", encoding="utf-8") as stream:
        process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            wait_for_service(process, args.port, args.startup_timeout)
            subprocess.run(client, cwd=ROOT, env=env, check=True)
        finally:
            stop_service(process)
    result = json.loads(output.read_text(encoding="utf-8"))
    if (result["errors"] or result["completed_programs"] != args.programs
            or result["successful_calls"] != 4 * args.programs):
        raise RuntimeError(f"incomplete workload, see {output}")
    return {key: result[key] for key in ("completed_programs", "successful_calls", "program_seconds",
                                        "call_seconds", "completion_tokens_per_s", "delta")}


def main(argv=None):
    args = arguments(argv)
    env = environment()
    policies = ("native", "pace") if args.action == "compare" else ("pace",)
    commands = {p: server_command(args, p) for p in policies}
    configs = {p: check_config(cmd, env, p) for p, cmd in commands.items()}
    if not args.config_only:
        check_files(args.model, env)
    if args.action == "check":
        return
    if sys.platform != "linux":
        raise RuntimeError("A3 execution requires Linux")
    folder = (args.output_dir or Path(time.strftime("pace-a3-%Y%m%d-%H%M%S"))).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    metadata = dict(servers=commands, configuration=configs, pypto_lib=env["PYPTO_LIB_ROOT"])
    (folder / "launch.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    summary = {p: run_policy(args, p, cmd, env, folder) for p, cmd in commands.items()}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Completed {args.action}. Results in {folder}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"A3 test failed: {exc}")
