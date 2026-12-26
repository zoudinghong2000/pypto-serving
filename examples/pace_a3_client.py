# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Replay a fixed four-call workflow against a dedicated DeepSeek V4.1 A3 server.

Run once per policy, using a fresh service and identical workload arguments.
PACE configures the server-wide root room. Use an idle test instance.
The synthetic dialogue is fixed so generated differences do not change later inputs.
"""

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import time
from urllib.parse import urlsplit
import uuid


PARENTS = {"root": [], "left": ["root"], "right": ["root"], "join": ["left", "right"]}
CONTROL = "/internal/benchmark/"


class RequestError(Exception):
    """Use only local error labels. Never print server bodies or request headers."""


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("pace", "native"), required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="HTTP(S) origin, without /v1")
    parser.add_argument("--model", help="default: first model from /v1/models")
    parser.add_argument("--programs", type=int, default=1, help="four chat requests per program")
    parser.add_argument("--concurrency", type=int, default=2, help="maximum concurrent chat requests")
    parser.add_argument("--prefix-words", type=int, default=512,
                        help="shared filler words per program, not tokenizer units")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=180., help="socket timeout in seconds")
    parser.add_argument("--root-interval", type=float, default=0., help="PACE root release period in seconds")
    parser.add_argument("--output", type=Path, help="JSON report, default: POLICY.json")
    parser.add_argument("--snapshot", type=Path, help="save a final PACE controller snapshot on a dedicated instance")
    args = parser.parse_args(argv)
    if min(args.programs, args.concurrency, args.max_tokens) < 1 or args.prefix_words < 0:
        parser.error("programs, concurrency and max-tokens must be positive; prefix-words must be nonnegative")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be finite and positive")
    if not 0 <= args.root_interval < args.timeout or (args.policy == "native" and args.root_interval):
        parser.error("root-interval must be nonnegative, below timeout and zero for native")
    try:
        url = urlsplit(args.base_url)
        valid = (url.scheme in {"http", "https"} and url.hostname and url.port != 0
                 and url.username is None and url.path in {"", "/"} and not url.query and not url.fragment)
    except ValueError:
        valid = False
    if not valid:
        parser.error("base-url must be an HTTP(S) origin without credentials, path, query or fragment")
    args.output = args.output or Path(args.policy + ".json")
    if args.snapshot and (args.policy != "pace" or args.snapshot.resolve() == args.output.resolve()):
        parser.error("--snapshot requires PACE and a separate output file")
    return args


def safe_label(value):
    # Only model and metric names are free-form server strings in the report.
    token = os.environ.get("BENCH_ENGINE_TOKEN")
    return value.replace(token, "[redacted]") if token else value


class Client:
    def __init__(self, args):
        self.args = args
        self.origin = urlsplit(args.base_url)
        self.run_id = uuid.uuid4().hex
        self.pace = args.policy == "pace"
        self.model = args.model

    def request(self, path, data=None):
        headers = {"Content-Type": "application/json"}
        if path.startswith(CONTROL):
            token = os.environ.get("BENCH_ENGINE_TOKEN", "")
            if not token or not self.pace:
                raise RequestError("PACE controls require BENCH_ENGINE_TOKEN")
            headers["Authorization"] = "Bearer " + token
        # A new direct connection for each request, with no proxy or redirect handling.
        cls = http.client.HTTPSConnection if self.origin.scheme == "https" else http.client.HTTPConnection
        conn = cls(self.origin.hostname, self.origin.port, timeout=self.args.timeout)
        try:
            body = json.dumps(data).encode() if data is not None else None
            conn.request("POST" if body else "GET", path, body, headers)
            response = conn.getresponse()
            if response.status != 200:
                raise RequestError(f"{path} HTTP {response.status}")
            result = json.load(response)
            if not isinstance(result, dict) or "error" in result:
                raise RequestError(f"{path} invalid response")
            return result
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise RequestError(f"{path} {type(exc).__name__}") from None
        finally:
            conn.close()

    def control(self, name, **fields):
        result = self.request(CONTROL + name, fields)
        key = "configured" if name == "root-room" else "released"
        if result.get(key) is not True:
            raise RequestError(f"{name} was not acknowledged")

    def counters(self):
        snapshot = self.request("/metrics/json")
        if ("pace" in snapshot) != self.pace:
            raise RequestError("server scheduler does not match --policy")
        values = Counter()
        for replica in snapshot["replicas"]:
            values.update(replica["counters"])
            for name in ("ttft", "tpot"):
                histogram = replica.get("histograms", {}).get(name, {})
                for key in ("count", "sum"):
                    values[f"{name}.{key}"] += histogram.get(key, 0)
        for group in ("counters", "ddr"):
            for key, value in snapshot.get("pace", {}).get(group, {}).items():
                values[f"pace.{group}.{key}"] = value
        return {safe_label(key): value for key, value in values.items() if isinstance(value, (float, int))}

    def chat(self, job, call):
        context = " archive" * self.args.prefix_words
        messages = [{"role": "user", "content": (
            f"Project {job}. Reference index:{context}\n"
            "Two boxes hold 21 and 34 files. Give a one-line counting plan.")}]
        if call != "root":
            prompt = {
                "left": "How many files are in the first box?",
                "right": "How many files are in the second box?",
                "join": "The counts are 21 and 34. What is the combined total?",
            }[call]
            messages += [{"role": "assistant", "content": "Count each box and sum the counts."},
                         {"role": "user", "content": prompt}]
        body = dict(model=self.model, messages=messages, max_tokens=self.args.max_tokens,
                    temperature=0, thinking=False, stream=False)
        if self.pace:
            body.update(job_id=job, this_func_call=call, parent_func_calls=PARENTS[call],
                        cache_salt=f"{self.run_id}:{job}", is_last_step=call == "join")
        start = time.perf_counter()
        result = self.request("/v1/chat/completions", body)
        latency = time.perf_counter() - start
        choice, usage = result["choices"][0], result["usage"]
        content = choice["message"]["content"]
        if (choice["finish_reason"] not in {"length", "stop"} or not isinstance(content, str)
                or not content.strip() or not isinstance(usage["prompt_tokens"], int)
                or not isinstance(usage["completion_tokens"], int) or usage["completion_tokens"] <= 0):
            raise RequestError("empty or incomplete chat response")
        return dict(job=job, call=call, latency_s=latency, prompt_tokens=usage["prompt_tokens"],
                    completion_tokens=usage["completion_tokens"], finish_reason=choice["finish_reason"],
                    content_sha256=hashlib.sha256(content.encode()).hexdigest())

    def replay(self, jobs, report, pool):
        # One queue for all branches, including single-worker runs. Only schedule
        # a child after successful completion of every direct parent.
        queue = deque((job, "root") for job in jobs)
        pending, started, seen_branch = {}, {}, set()
        while queue or pending:
            while queue and len(pending) < self.args.concurrency:
                job, call = queue.popleft()
                if call == "root":
                    started[job] = time.perf_counter()
                pending[pool.submit(self.chat, job, call)] = (job, call)
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                job, call = pending.pop(future)
                try:
                    report["requests"].append(future.result())
                except Exception as exc:
                    raise RequestError(f"{job}/{call} {error_label(exc)}") from None
                if call == "root":
                    queue.extend(((job, "left"), (job, "right")))
                elif call == "join":
                    latency = time.perf_counter() - started[job]
                    if self.pace:
                        self.control("program-terminal", run_id=self.run_id, program_id=job)
                    report["program_latency_s"][job] = latency
                elif job in seen_branch:
                    queue.append((job, "join"))
                else:
                    seen_branch.add(job)


def error_label(exc):
    return str(exc) if isinstance(exc, RequestError) else type(exc).__name__


def latency_summary(values):
    ordered = sorted(values)
    return {f"p{p}": ordered[math.ceil(len(ordered) * p / 100) - 1] for p in (50, 95, 99)} if ordered else {}


def run(args):
    client = Client(args)
    jobs = [f"job{i:06d}" for i in range(args.programs)]
    report = dict(run_id=client.run_id, policy=args.policy, programs=args.programs, concurrency=args.concurrency,
                  prefix_words=args.prefix_words, max_tokens=args.max_tokens, root_interval_s=args.root_interval,
                  requests=[], program_latency_s={}, errors=[])
    pool = ThreadPoolExecutor(max_workers=args.concurrency)
    configured, begin = False, None
    try:
        if client.request("/health").get("status") != "ok":
            raise RequestError("server is not ready")
        if not client.model:
            client.model = client.request("/v1/models")["data"][0]["id"]
        report["model"] = safe_label(client.model)
        if report["model"] != client.model:
            raise RequestError("model contains a control credential")
        report["before"] = client.counters()
        if client.pace:
            group = [f"{client.run_id}:{job}" for job in jobs] if args.root_interval else []
            client.control("root-room", interval_s=args.root_interval, programs=group)
            configured = True
        begin = time.perf_counter()
        client.replay(jobs, report, pool)
    except (Exception, KeyboardInterrupt) as exc:
        report["errors"].append(error_label(exc))
        if configured:
            try:
                client.control("abort-run", run_id=client.run_id)
            except Exception as cleanup:
                report["errors"].append("abort-run failed: " + error_label(cleanup))
    finally:
        # Abort first so the server can release in-flight requests before we join.
        pool.shutdown(wait=True, cancel_futures=True)
    if begin is not None:
        elapsed = time.perf_counter() - begin
        rows = report["requests"]
        report.update(elapsed_s=elapsed, successful_calls=len(rows), completed_programs=len(report["program_latency_s"]),
                      call_seconds=latency_summary(r["latency_s"] for r in rows),
                      program_seconds=latency_summary(report["program_latency_s"].values()),
                      completion_tokens_per_s=sum(r["completion_tokens"] for r in rows) / elapsed)
        try:
            before, after = report["before"], client.counters()
            report["after"] = after
            report["delta"] = {k: after.get(k, 0) - before.get(k, 0) for k in before.keys() | after.keys()}
            if args.snapshot:
                state = client.request(CONTROL + "pace")
                snapshot = json.dumps(state, indent=2, allow_nan=False)
                if json.dumps(os.environ["BENCH_ENGINE_TOKEN"])[1:-1] in snapshot:
                    raise RequestError("unsafe controller snapshot")
                args.snapshot.parent.mkdir(parents=True, exist_ok=True)
                args.snapshot.write_text(snapshot + "\n", encoding="utf-8")
        except Exception as exc:
            report["errors"].append("end metrics failed: " + error_label(exc))
    return report


def main(argv=None):
    args = arguments(argv)
    report = run(args)
    output = json.dumps(report, sort_keys=True, indent=2)
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    except OSError as exc:
        report["errors"].append("output failed: " + type(exc).__name__)
    print(json.dumps({k: v for k, v in report.items() if k not in {
        "requests", "before", "after", "program_latency_s"}}))
    return int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
