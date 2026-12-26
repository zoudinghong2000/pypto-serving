# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise the standalone PACE benchmark over local HTTP without device imports."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from types import SimpleNamespace

import pytest

from examples import pace_a3_client as client


@pytest.fixture
def service(monkeypatch):
    state = SimpleNamespace(controls=[], chats=[], requests=[], policy="pace", failure=None, token="test-token")
    monkeypatch.setenv("BENCH_ENGINE_TOKEN", state.token)
    state.inflight = threading.Event()
    state.aborted = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, data, status=200):
            self.send_response(status)
            if status == 302:
                self.send_header("Location", "/redirected")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        def do_GET(self):
            state.requests.append((self.path, self.headers.get("Authorization")))
            if self.path == "/health":
                return self.send({"status": "ok"})
            if self.path == "/v1/models":
                model = "v41-" + state.token if state.failure == "echo" else "v41"
                return self.send({"data": [{"id": model}]})
            if self.path == "/metrics/json":
                n = len(state.chats)
                metrics = dict(replicas=[{"counters": {"generation_tokens": n * 3}}])
                if state.policy == "pace":
                    metrics["pace"] = {"counters": {"event:first_execution": n}, "ddr": {"loaded_bytes": n}}
                return self.send(metrics)
            self.send({}, 404)

        def do_POST(self):
            state.requests.append((self.path, self.headers.get("Authorization")))
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.startswith(client.CONTROL):
                name = self.path.split("/")[-1]
                state.controls.append((name, data))
                if name == "abort-run":
                    state.aborted.set()
                if state.failure == "redirect":
                    return self.send({}, 302)
                return self.send(dict(configured=True, released=True))
            if self.path != "/v1/chat/completions":
                return self.send({}, 404)
            state.chats.append(data)
            if state.failure == "pending":
                if data["this_func_call"] == "left":
                    state.inflight.wait(2)
                    return self.send({}, 429)
                if data["this_func_call"] == "right":
                    state.inflight.set()
                    state.cleaned_before_join = state.aborted.wait(2)
            if state.failure == "queue":
                return self.send({"error": state.token}, 429)
            text = "" if state.failure == "empty" else "sample answer"
            self.send(dict(choices=[dict(message=dict(content=text), finish_reason="stop")],
                           usage=dict(prompt_tokens=512, completion_tokens=3)))

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        state.url = "http://127.0.0.1:" + str(server.server_port)
        thread = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
        thread.start()
        try:
            yield state
        finally:
            server.shutdown()
            thread.join()


def replay(tmp_path, service, *extra, expected=0):
    path = tmp_path / "result.json"
    code = client.main(["--policy", service.policy, "--base-url", service.url,
                        "--timeout", "5", "--output", str(path), *extra])
    assert code == expected
    output = path.read_text(encoding="utf-8")
    assert service.token not in output
    return json.loads(output)


@pytest.mark.parametrize("concurrency", [1, 4])
def test_pace_replay(tmp_path, service, concurrency):
    report = replay(tmp_path, service, "--programs", "3", "--concurrency", str(concurrency),
                    "--root-interval", "1", "--max-tokens", "8")
    assert report["completed_programs"] == 3 and report["successful_calls"] == 12
    assert report["delta"]["generation_tokens"] == 36
    assert report["delta"]["pace.counters.event:first_execution"] == 12
    assert report["delta"]["pace.ddr.loaded_bytes"] == 12
    assert report["completion_tokens_per_s"] > 0
    assert report["call_seconds"]["p95"] > 0
    assert len(service.controls) == 4 and service.controls[0][0] == "root-room"
    room = service.controls[0][1]
    assert room["interval_s"] == 1
    run = report["run_id"]
    for i in range(3):
        job = f"job{i:06d}"
        assert f"{run}:{job}" in room["programs"]
        seen = set()
        for row in service.chats:
            if row["job_id"] != job:
                continue
            call = row["this_func_call"]
            assert row["cache_salt"] == f"{run}:{job}"
            assert row["model"] == "v41" and row["max_tokens"] == 8
            assert row["is_last_step"] == (call == "join")
            assert row["parent_func_calls"] == client.PARENTS[call]
            assert set(row["parent_func_calls"]) <= seen
            seen.add(call)
        assert seen == {"root", "left", "right", "join"}
        assert ("program-terminal", {"program_id": job, "run_id": run}) in service.controls
    for path, auth in service.requests:
        assert auth == ("Bearer " + service.token if path.startswith(client.CONTROL) else None)


def test_native_has_same_fixed_inputs_without_control_fields(tmp_path, service, monkeypatch):
    replay(tmp_path, service, "--concurrency", "1")
    assert service.controls[0][1] == {"interval_s": 0, "programs": []}
    pace = service.chats.copy()
    service.chats.clear()
    service.controls.clear()
    service.policy = "native"
    monkeypatch.delenv("BENCH_ENGINE_TOKEN")
    replay(tmp_path, service, "--concurrency", "1")
    assert len(service.chats) == 4 and not service.controls
    for native, annotated in zip(service.chats, pace, strict=True):
        assert "job_id" not in native and "cache_salt" not in native
        assert all(annotated[key] == value for key, value in native.items())


@pytest.mark.parametrize("failure", ["queue", "empty"])
def test_bad_chat_aborts_only_this_run(tmp_path, service, failure, capsys):
    service.failure = failure
    report = replay(tmp_path, service, expected=1)
    assert report["errors"] and report["completed_programs"] == 0
    if failure == "queue":
        assert "HTTP 429" in report["errors"][0]
    assert len(service.chats) == 1
    assert service.controls[-1] == ("abort-run", {"run_id": report["run_id"]})
    assert service.token not in capsys.readouterr().out


def test_controls_do_not_follow_redirects(tmp_path, service):
    service.failure = "redirect"
    report = replay(tmp_path, service, expected=1)
    assert "HTTP 302" in report["errors"][0]
    assert all(path != "/redirected" for path, _ in service.requests)
    assert not service.chats


def test_policy_mismatch_and_missing_token(tmp_path, service, monkeypatch):
    monkeypatch.delenv("BENCH_ENGINE_TOKEN")
    report = replay(tmp_path, service, expected=1)
    assert "BENCH_ENGINE_TOKEN" in report["errors"][0]
    report = replay(tmp_path, service, "--policy", "native", expected=1)
    assert "does not match" in report["errors"][0]
    assert not service.chats and not service.controls


def test_failure_aborts_before_waiting_for_sibling(tmp_path, service):
    service.failure = "pending"
    report = replay(tmp_path, service, expected=1)
    assert service.cleaned_before_join
    assert "HTTP 429" in report["errors"][0]
    assert {item["this_func_call"] for item in service.chats} == {"root", "left", "right"}


def test_report_redacts_echoed_token(tmp_path, service, capsys):
    service.failure = "echo"
    report = replay(tmp_path, service, expected=1)
    assert not service.chats and not service.controls
    assert report["model"] == "v41-[redacted]"
    assert service.token not in capsys.readouterr().out


@pytest.mark.parametrize("policy", ["pace", "native"])
def test_client_through_v41_engine(tmp_path, monkeypatch, policy):
    """Run the actual FastAPI app, scheduler, engine loop and IPC with a CPU token source."""
    import asyncio
    from io import BytesIO
    from queue import Queue
    import time

    from fastapi.testclient import TestClient

    from pypto_serving.config.types import GenerateConfig
    from pypto_serving.serving.server.ipc import ReleaseResult, StepResult, decode_command, encode_result
    from pypto_serving.serving.server.server import ServingServer
    from tests.unit.serving.sched.test_pace_a3 import available, drained, make_engine
    from tests.unit.serving.server.test_v41_agent_protocol import _V41ChatTokenizer

    engine = make_engine(asynchronous=True, policy=policy)
    core = engine.single_core()
    core.tokenizer = engine.tokenizer = _V41ChatTokenizer()
    scheduler = core.scheduler
    scheduler.clock = time.monotonic
    free = available(scheduler)
    token, = core.tokenizer.encode("x")

    def worker(raw):
        cmd = decode_command(raw)
        if cmd.finished_request_ids:
            core._output_queue.put(encode_result(ReleaseResult(cmd.finished_request_ids, cmd.step_id)))
        ids = {row.request_id: [token] for row in (*cmd.prefill_requests, *cmd.decode_requests)}
        core._output_queue.put(encode_result(StepResult(new_tokens=ids, step_id=cmd.step_id)))

    core._input_queue = SimpleNamespace(put=worker)
    core._output_queue = Queue()
    core._worker_process = SimpleNamespace(is_alive=lambda: True)
    core._step_timeout = 3
    app = ServingServer(engine, "test-v41", GenerateConfig()).app
    monkeypatch.setenv("BENCH_ENGINE_TOKEN", "integration-only")

    async def bounded(scope, receive, send):
        # The TestClient transport bypasses the benchmark socket timeout.
        if scope["type"] == "http":
            await asyncio.wait_for(app(scope, receive, send), timeout=5)
        else:
            await app(scope, receive, send)

    class Connection(BytesIO):
        def __init__(self, host, port, timeout):
            super().__init__()

        def request(self, method, path, body, headers):
            response = transport.request(method, path, content=body, headers=headers, follow_redirects=False)
            self.write(response.content)
            self.seek(0)
            self.status = response.status_code

        def getresponse(self):
            return self

    monkeypatch.setattr(client.http.client, "HTTPConnection", Connection)
    output = tmp_path / "report.json"
    with TestClient(bounded) as transport:
        core._running = True
        core._loop_task = transport.portal.start_task_soon(core._engine_loop)
        try:
            extra = ["--snapshot", str(tmp_path / "controller.json")] if policy == "pace" else []
            code = client.main(["--policy", policy, "--prefix-words", "64", "--max-tokens", "3",
                                "--root-interval", "0.01" if policy == "pace" else "0", "--output", str(output),
                                *extra])
        finally:
            core._running = False
            core._loop_task.result(timeout=5)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert code == 0, report["errors"]
    assert report["successful_calls"] == 4 and report["completed_programs"] == 1
    assert report["delta"]["generation_tokens"] == 12
    assert report["delta"]["requests_finished"] == 4
    assert report["delta"]["ttft.count"] == report["delta"]["tpot.count"] == 4
    assert report["delta"]["prefix_cache_hits"] > 0
    assert not core._request_contexts and not core._worker_known_req_ids and not scheduler.requests
    if policy == "pace":
        controller = json.loads((tmp_path / "controller.json").read_text(encoding="utf-8"))
        assert controller["identity"]["native_policy_package"]
        assert controller["metrics"]["waiting"] == controller["metrics"]["running"] == 0
        assert report["delta"]["pace.counters.event:root_release"] == 1
        assert scheduler.terminal_programs == {report["run_id"] + ":job000000"}
        assert not scheduler.calls
        drained(scheduler, free)
