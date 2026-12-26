# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise PACE through the asynchronous engine and HTTP routes without a worker."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from pypto_serving.config.types import GenerateConfig
from pypto_serving.serving.pace.bridge import ProgramCall
from pypto_serving.serving.sched.scheduler import SchedulerOutput
from pypto_serving.serving.server.server import ServingServer
from tests.unit.serving.sched.test_pace_a3 import make_engine, request, submit
from tests.unit.serving.server.test_v41_agent_protocol import _V41ChatTokenizer


def _engine():
    engine = make_engine(asynchronous=True)
    engine.single_core().tokenizer = engine.tokenizer = _V41ChatTokenizer()
    engine.scheduler.configure_root_room([], 0)
    return engine


@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("queue_full", [False, True])
def test_late_admission_failure_after_http_validation(chat, stream, queue_full, monkeypatch):
    engine = _engine()
    core = engine.single_core()
    scheduler = core.scheduler
    scheduler.max_queued = 1
    scheduler.queue_timeout_s = 1
    add = scheduler.add_request

    def drive(req):
        # Another client can fill the queue while this prompt is tokenized.
        if queue_full:
            add(request("other"))
        add(req)
        scheduler.now += 2
        assert not core._try_dispatch_step()

    monkeypatch.setattr(scheduler, "add_request", drive)
    server = ServingServer(engine, "test", GenerateConfig(max_new_tokens=8))
    payload = dict(messages=[dict(role="user", content="Hi")]) if chat else dict(prompt="Hi")
    path = "/v1/chat/completions" if chat else "/v1/completions"
    with TestClient(server.app) as client:
        response = client.post(path, json=dict(payload, stream=stream))
    status = 429 if queue_full else 504
    if stream:
        assert response.status_code == 200
        frames = response.text.strip().split("\n\n")
        assert len(frames) == 2 and frames[-1] == "data: [DONE]"
        error = json.loads(frames[0].removeprefix("data: "))["error"]
    else:
        assert response.status_code == status
        error = response.json()["error"]
    assert error["code"] == status
    assert error["type"] == ("rate_limit_error" if queue_full else "timeout_error")
    if not queue_full:
        assert error["message"] == "queue_timeout"
    else:
        scheduler.abort_request("other")
    assert not core._request_contexts and not scheduler.context.requests


@pytest.mark.parametrize("external", [False, True])
def test_expired_request_cannot_reregister_during_deferred_publish(external):
    async def run():
        engine = _engine()
        core = engine.single_core()
        scheduler = core.scheduler
        scheduler.execution_timeout_s = 1
        sent = []
        if external:
            class Detokenizer:
                is_alive = staticmethod(lambda: True)
                submit_batch = staticmethod(sent.append)

            core._detokenizer = Detokenizer()
        call = ProgramCall.parse("p", "root", [], "run")
        outputs = engine.add_request("r", "prompt", GenerateConfig(max_new_tokens=8), pace_call=call)
        consumer = asyncio.create_task(anext(outputs))
        await asyncio.sleep(0)
        plan = submit(scheduler)
        core._build_step_command(plan, [], step_id=1)
        token = engine.tokenizer.encode("a")[0]
        core._process_step_output(plan, {"r": [token]}, defer_publish=True)
        # The engine schedules first, then publishes the previous step's text.
        scheduler.now += 2
        assert not core._try_dispatch_step()
        core._flush_deferred_publish()
        with pytest.raises(ValueError, match="execution_timeout"):
            await asyncio.wait_for(consumer, 1)
        assert not sent
        assert not core._detok_registered_req_ids and not core._local_detok_registered_req_ids
        assert core._pending_free_ids == ["r"] and not core._request_contexts
        assert scheduler.calls["run:p"]["root"] == "cancelled"
        scheduler.program_terminal("run", "p")

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["step", "fatal", "abort_before_pause_ack", "abort_after_pause_ack"])
def test_failure_releases_parser_and_waits_for_final_worker_ack(failure):
    async def run():
        engine = _engine()
        core = engine.single_core()
        scheduler = core.scheduler
        call = ProgramCall.parse("p", "root", [], "run")
        config = GenerateConfig(max_new_tokens=8, stream=True, seed=41, temperature=0.8)
        outputs = engine.add_request("r", "prompt", config, pace_call=call)
        consumer = asyncio.create_task(anext(outputs))
        await asyncio.sleep(0)
        plan = submit(scheduler)
        core._build_step_command(plan, [], step_id=1)
        core._process_step_output(plan, {"r": engine.tokenizer.encode("a")})
        assert not (await asyncio.wait_for(consumer, 1)).finished
        assert core._local_detok_registered_req_ids == {"r"}
        ctx = core._request_contexts["r"]
        if failure == "step":
            core._handle_step_error(2, submit(scheduler), result_pending=False)
        elif failure == "fatal":
            core._handle_executor_fatal("worker failed")
        else:
            scheduler._preempt_request(ctx.request, set(), {}, SchedulerOutput())
            pause = core._build_step_command(SchedulerOutput(), ["r"], step_id=2)
            assert pause.retain_sampler_ids == ("r",)
            if failure == "abort_before_pause_ack":
                await engine.abort_request("r")
            core._acknowledge_worker_frees(["r"], 2)
            if failure == "abort_after_pause_ack":
                await engine.abort_request("r")
        assert not core._local_detok_registered_req_ids
        assert not ctx.worker_release_done.is_set()
        assert core._pending_free_ids == ["r"]
        final = core._build_step_command(SchedulerOutput(), core._pending_free_ids, step_id=3)
        assert not final.retain_sampler_ids
        core._acknowledge_worker_frees(["r"], 3)
        assert (await asyncio.wait_for(anext(outputs), 1)).finish_reason in {"error", "FINISHED_ABORTED"}
        await outputs.aclose()
        assert not core._request_contexts and not scheduler.context.requests
        assert scheduler.calls["run:p"]["root"] == "cancelled"
        scheduler.program_terminal("run", "p")

    asyncio.run(run())
