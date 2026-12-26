# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise the integrated controller and A3 pool metadata without spawning a worker."""

from collections import Counter
from types import SimpleNamespace

import pytest

from pypto_serving.config.types import RuntimeConfig
from pypto_serving.model.deepseek_v41_a3.serving_config import configure
from pypto_serving.model.deepseek_v41_a3.weights import V41_A3_DEFAULTS
from pypto_serving.model.serving_config import ServingOptions
from pypto_serving.serving.engine.async_engine import AsyncLLMEngine, EngineConfig
from pypto_serving.serving.pace.adapter import PaceScheduler
from pypto_serving.serving.pace.bridge import ProgramCall
from pypto_serving.serving.sched.scheduler import Request


def make_engine(*, slots=16, prefix=True, asynchronous=False, dplb=False, policy="pace"):
    text_config = dict(
        num_hidden_layers=len(V41_A3_DEFAULTS.compress_ratios),
        kv_source_layer_ids=list(V41_A3_DEFAULTS.kv_source_layer_ids),
        compress_ratios=list(V41_A3_DEFAULTS.compress_ratios),
    )
    settings = configure(ServingOptions(
        model_dir="unused", checkpoint={"text_config": text_config},
        runtime=RuntimeConfig(page_size=128, max_batch_size=slots, max_seq_len=8192,
                              max_num_batched_tokens=8192),
        platform="a2a3", devices=tuple(range(16)), tp_size=4, dp_size=4, ep_size=16,
        data_parallel_routing="least_pending_tokens", lm_head_tp=None, pd_role=None,
        enable_chunked_prefill=True, long_prefill_token_threshold=4096,
        enable_prefix_caching=prefix, eplb=None,
    ))
    config = EngineConfig(
        model_id="v41-a3", platform="a2a3", parallel_config=settings.parallel,
        executor_cls=settings.executor_cls, executor_kwargs=settings.executor_kwargs,
        runtime_config=settings.runtime, max_num_running_reqs=slots,
        max_num_scheduled_tokens=settings.runtime.max_num_batched_tokens,
        long_prefill_token_threshold=4096, enable_prefix_cache=prefix,
        async_scheduling=asynchronous,
    )
    config.scheduler_policy = policy
    config.enable_dplb = dplb
    engine = AsyncLLMEngine(config, SimpleNamespace(bos_token_id=None, eos_token_id=None))
    assert len(engine._cores) == 1
    engine.kv_cache_manager.init_groups(settings.runtime.kv_cache_groups, max_batch_size=slots)
    s = engine.scheduler
    s.now = 0.
    s.clock = lambda: s.now
    return engine


def available(s):
    cache = s.kv_cache_manager
    return tuple(cache.group_num_free_blocks(g, p) for g in cache.group_names for p in range(4))


def request(rid, length=768, *, job=None, parents=(), salt="run", count=2, token=7):
    call = ProgramCall.parse(job, rid, list(parents), salt) if job else None
    return Request(rid, [token] * length, max_new_tokens=count, pace_call=call)


def submit(s):
    plan = s.schedule()
    assert not plan.rejected_requests
    if s.config.async_scheduling:
        s.advance_after_schedule(plan)
    return plan


def ack(s, plan, token=91):
    s.now += 0.01
    return s.update_from_output(plan, {x.request.request_id: [token] for x in plan.scheduled_requests})


def step(s):
    plan = submit(s)
    batch = plan.scheduled_requests
    assert batch and len({x.is_prefill for x in batch}) == 1
    stats = [(x.request.request_id, x.request.prefix_cache_hit_tokens,
              x.num_computed_tokens, x.num_new_tokens, x.cache_partition) for x in batch]
    ack(s, plan)
    return stats


def drained(s, free):
    assert not s.has_work() and not s.requests and available(s) == free
    assert not s.context.requests and not s.outstanding and not s.dispatches and not s.batch_by_row
    assert not s.path_state.requests and not s.path_state.inflight_by_program
    assert not s.controller.telemetry.pending and not s.controller.speed.pending


@pytest.mark.parametrize("slots", [16, 48])
@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("dplb", [False, True])
@pytest.mark.parametrize("dependency", [False, True])
def test_priority_across_partitions(slots, prefix, asynchronous, dplb, dependency):
    s = make_engine(slots=slots, prefix=prefix, asynchronous=asynchronous, dplb=dplb).scheduler
    assert isinstance(s, PaceScheduler)
    s.configure_root_room([], 0)
    free = available(s)
    s.add_request(request("parent", 512, job="p"))
    s.now = 10
    step(s)
    step(s)
    for i in range(slots):
        s.add_request(request(f"cold{i}", 640, job=f"p{i}", token=500 + i))
    s.now += 0.01
    if dependency:
        s.add_request(request("last", 640, job="p", parents=("parent",), token=100))
    else:
        s.add_request(request("last", 640, job="hot"))
    s.now += 0.1
    first = step(s)
    assert len(first) == slots
    assert Counter(row[4] for row in first) == {p: slots // 4 for p in range(4)}
    assert any(row[0] == "last" for row in first) == (dependency or prefix)
    rows = list(first)
    for _ in range(10):
        if not s.has_work():
            break
        rows.extend(step(s))
    assert len(rows) == 2 * (slots + 1)
    last = next(row for row in rows if row[0] == "last")
    if prefix and not dependency:
        assert last[1] > 0 and last[2] == last[1] - 128 and last[2] + last[3] == 640
    else:
        assert last[1:4] == (0, 0, 640)
    drained(s, free)


def test_program_lifecycle_root_room_join_and_plain_requests():
    s = make_engine().scheduler
    free = available(s)
    s.configure_root_room(["run:p"], 4)
    s.add_request(request("left", job="p", count=1))
    s.add_request(request("right", job="p", count=1))
    s.add_request(request("plain", count=1))
    assert [r[0] for r in step(s)] == ["plain"]
    assert s.metrics()["root_pending"] == 2
    with pytest.raises(ValueError, match="causally"):
        s.add_request(request("join", job="p", parents=("left", "right")))
    with pytest.raises(ValueError, match="Duplicate"):
        s.add_request(request("left", job="p"))
    with pytest.raises(ValueError, match="active"):
        s.program_terminal("run", "p")
    s.now = 3.99
    assert submit(s).is_empty
    s.now = 4
    assert {r[0] for r in step(s)} == {"left", "right"}
    s.add_request(request("join", job="p", parents=("left", "right", "left"), count=1))
    assert step(s)[0][0] == "join"
    s.program_terminal("run", "p")
    with pytest.raises(ValueError, match="terminal"):
        s.add_request(request("again", job="p"))
    assert not s.calls and not s.path_state.completed_path_wait_by_func
    drained(s, free)


def test_namespaces_include_entire_salt_but_dependency_keys_use_run():
    s = make_engine().scheduler
    s.configure_root_room([], 0)
    for rid, salt, namespace, hit in (
        ("a", "r:1", "ns", False), ("b", "r:2", "ns", False),
        ("c", "r:1", "other", False), ("d", "r:1", "ns", True),
    ):
        req = request(rid, count=1)
        req.pace_call = ProgramCall.parse("p", rid, [], salt, namespace=namespace)
        assert req.pace_call.program == "r:p"
        s.add_request(req)
        assert (step(s)[0][1] > 0) == hit
    s.program_terminal("r", "p")


def test_program_limit_counts_staged_requests_and_allows_other_programs():
    from dataclasses import replace
    s = make_engine().scheduler
    s.pace_config = replace(s.pace_config, max_inflight_per_program=1)
    s.path_state.max_inflight_per_program = 1
    s.configure_root_room([], 0)
    for label, job in (("a", "p"), ("b", "p"), ("c", "q")):
        s.add_request(request(label, job=job, count=1))
    assert [x[0] for x in step(s)] == ["a", "c"]
    assert step(s)[0][0] == "b"


def test_real_forced_ratio_controller_isolates_and_restores():
    s = make_engine().scheduler
    s.configure_root_room([], 0)
    s.add_request(request("old", job="old", count=1))
    s.now = 31
    s.add_request(request("new", job="new", count=1))
    first = step(s)
    assert [row[0] for row in first] == ["new"]
    assert "run:old" not in s.controller.selected
    assert step(s)[0][0] == "old"
    assert not s.controller.pending_probe_program


@pytest.mark.parametrize("asynchronous", [False, True])
def test_replay_includes_confirmed_decode_only(asynchronous, monkeypatch):
    s = make_engine(asynchronous=asynchronous).scheduler
    s.configure_root_room([], 0)
    free = available(s)
    req = request("target", job="p", count=5)
    s.add_request(req)
    step(s)
    step(s)
    assert req.output_token_ids == [91, 91]
    gate = s.controller
    with monkeypatch.context() as m:
        # Hold a deterministic gate decision while exercising the real preemption path.
        gate.cost.active = True
        gate._set_selected(set(), "test")
        m.setattr(gate, "before_schedule", lambda: None)
        paused = submit(s)
        assert paused.is_empty and paused.preempted_requests == [req]
        assert available(s) == free
        assert req.prefill_token_ids == [7] * 768 + [91, 91]
        gate.cost.active = False
        gate._set_selected({"run:p"}, "test")
    replay = submit(s)
    item, = replay.scheduled_requests
    assert item.resumed_from_preemption or item.is_prefill
    assert item.num_computed_tokens + item.num_new_tokens == 770
    ack(s, replay, 92)
    step(s)
    step(s)
    assert req.output_token_ids == [91, 91, 92, 91, 91]
    assert s.counters["replayed_tokens"] > 0 and s.counters["event:resumed"] == 1
    drained(s, free)


@pytest.mark.parametrize("discard", [False, True])
def test_abort_or_failure_with_two_inflight_steps(discard):
    s = make_engine(asynchronous=True).scheduler
    s.configure_root_room([], 0)
    free = available(s)
    req = request("root", job="p", count=10)
    s.add_request(req)
    step(s)
    first, second = submit(s), submit(s)
    assert s.outstanding["root"] == 2
    s.abort_request("root")
    for plan in (first, second):
        if discard:
            s.discard_scheduled_request(plan.scheduled_requests[0])
        else:
            assert not ack(s, plan)
    assert req.output_token_ids == [91]
    with pytest.raises(ValueError, match="causally"):
        s.add_request(request("child", job="p", parents=("root",)))
    drained(s, free)


@pytest.mark.parametrize("withdraw", [False, True])
def test_shared_ddr_restore_and_isolation_drain_pins(withdraw, monkeypatch):
    from pypto_serving.serving.memory.tiering.cache import TieredCache
    from tests.unit.serving.memory.test_cache_offload import Backend, evict
    s = make_engine().scheduler
    cache = s.kv_cache_manager
    backend = Backend()
    cache.tiering = tier = TieredCache(cache, backend, 200_000)
    s.configure_root_room([], 0)
    free = available(s)
    s.add_request(request("prime", job="p", count=1))
    step(s)
    tier.progress()
    tier.progress()
    assert tier.has_offloaded_pages
    evict(cache)
    backend.hold = True
    s.add_request(request("next", job="q", count=1))
    assert submit(s).is_empty and tier.pending and tier.loads
    if withdraw:
        gate = s.controller
        with monkeypatch.context() as m:
            m.setattr(gate, "before_schedule", lambda: None)
            gate._set_selected({"run:p"}, "test")
            assert submit(s).is_empty
            assert not tier.pending and tier.loads
            assert available(s) != free
    for future in backend.waiting:
        future.set_result(dict(bytes=1, stopped=True, native_completed=True))
    backend.hold = False
    tier.progress()
    if withdraw:
        assert not tier.loads and available(s) == free
        assert s.counters["withdrawn_loads"] == 1
        s.abort_request("next")
    else:
        row, = step(s)
        assert row[1] == 512 and row[2] == 384
        assert s.counters["restored_prefix_gain_tokens"] == 512
        assert not tier.pending and not tier.loads
        tier.progress()
        tier.progress()
    drained(s, free)


def test_native_unchanged_and_invalid_policy_rejected():
    from pypto_serving.serving.sched.scheduler import Scheduler
    assert type(make_engine(policy="native").scheduler) is Scheduler
    with pytest.raises(ValueError, match="Unknown"):
        make_engine(policy="unsupported")


def test_wait_limits_and_timeout_do_not_reclassify_replay():
    from pypto_serving.serving.pace.adapter import PaceQueueFull
    s = make_engine().scheduler
    s.max_queued = 1
    s.queue_timeout_s = 1
    s.execution_timeout_s = 3
    s.add_request(request("root", job="a"))
    with pytest.raises(PaceQueueFull):
        s.add_request(request("other"))
    s.now = 1
    assert s.schedule().rejected_requests == {"root": "queue_timeout"}
    s.add_request(request("run", count=20))
    step(s)
    s.now = 3
    assert step(s)
    s.now = 4
    assert s.schedule().rejected_requests == {"run": "execution_timeout"}
    assert not s.requests and not s.context.requests


def test_busy_prefix_retries_only_once_before_cold_admission():
    s = make_engine(slots=4).scheduler
    free = available(s)
    s.add_request(request("hot", count=10))
    step(s)
    s.add_request(request("cold", count=1))
    assert step(s)[0][0] == "hot"
    assert submit(s).is_empty and s.counters["prefix_deferrals"] == 1
    assert step(s)[0][0] == "hot"
    cold, = step(s)
    assert cold[0] == "cold" and cold[1] == 0
    assert s.counters["cold_fallbacks"] == 1 and s.counters["lost_prefix_tokens"] == 512
    s.abort_request("hot")
    drained(s, free)


@pytest.mark.parametrize("asynchronous", [True, False])
def test_generated_history_is_private_and_restarts_beyond_prompt(asynchronous):
    from pypto_serving.serving.memory.tiering.cache import TieredCache
    from tests.unit.serving.memory.test_cache_offload import Backend, evict
    s = make_engine(asynchronous=asynchronous).scheduler
    cache = s.kv_cache_manager
    cache.tiering = tier = TieredCache(cache, Backend(), 200_000)
    free = available(s)
    req = request("long", 64, count=330)
    s.add_request(req)
    for _ in range(320):
        step(s)
    assert len(req.output_token_ids) == 320
    from pypto_serving.serving.sched.scheduler import SchedulerOutput
    s._preempt_request(req, set(), {}, SchedulerOutput())
    assert s.counters["history_checkpoints"] == 1
    tier.progress()
    tier.progress()
    evict(cache)
    assert submit(s).is_empty and tier.pending
    tier.progress()
    plan = submit(s)
    item, = plan.scheduled_requests
    assert req.prefix_cache_hit_tokens == 256 and item.num_computed_tokens == 128
    assert item.num_new_tokens == 256
    assert req.prefill_token_slice(128, 384) == [91] * 256
    ack(s, plan, 92)
    assert req.output_token_ids == [91] * 320 + [92]
    tier.progress()
    tier.progress()
    s.abort_request("long")
    other = request("identical", count=1)
    other.prompt_token_ids = [7] * 64 + [91] * 320
    s.add_request(other)
    assert step(s)[0][1] == 0
    tier.progress()
    tier.progress()
    drained(s, free)


def test_real_cost_signal_and_demand_trigger_isolation_without_eviction():
    s = make_engine().scheduler
    s.admission_tokens = 1024
    s.configure_root_room([], 0)
    s.add_request(request("first", job="a", count=1))
    s.add_request(request("second", job="b", count=1))
    g = s.controller
    assert g.capacity_blocks == 8 and s.context.cache.capacity_blocks > 8
    for t in range(21):
        g.cost.observe(t, 512, 1)
    assert g.cost.active
    s.now = 20.1
    assert [row[0] for row in step(s)] == ["first"]
    assert "run:b" not in g.selected
    assert [row[0] for row in step(s)] == ["second"]


def test_confirmed_parent_requires_consumer_ack_or_cancellation():
    s = make_engine().scheduler
    s.configure_root_room([], 0)
    for label, success in (("a", False), ("b", True)):
        req = request(label, job="p", count=1)
        req.pace_wait_delivery = True
        s.add_request(req)
        step(s)
        child = request("child", job="p", parents=(label,), count=1)
        with pytest.raises(ValueError, match="causally"):
            s.add_request(child)
        s.delivery_result(req, success)
        if success:
            s.add_request(child)
            step(s)
        else:
            with pytest.raises(ValueError, match="causally"):
                s.add_request(child)
    s.program_terminal("run", "p")


@pytest.mark.parametrize("stream", [False, True])
def test_http_protocol_controls_and_metrics(stream, monkeypatch):
    from fastapi.testclient import TestClient
    from pypto_serving.config.types import GenerateConfig
    from pypto_serving.serving.engine.async_engine import TokenOutput
    from pypto_serving.serving.server.server import ServingServer
    from tests.unit.serving.server.test_streaming_usage import _FakeEngine
    engine = make_engine()
    fake = _FakeEngine([TokenOutput(text="ok", text_delta="ok", finished=True, finish_reason="FINISHED_LENGTH")])
    engine.tokenizer = fake.tokenizer
    engine.add_request = fake.add_request
    server = ServingServer(engine, "deepseek", GenerateConfig())
    monkeypatch.setenv("BENCH_ENGINE_TOKEN", "test-only")
    header = {"Authorization": "Bearer test-only"}
    room = {"programs": ["run:p"], "interval_s": 0}
    body = dict(messages=[dict(role="user", content="Hello")], stream=stream, job_id="p",
                this_func_call="root", parent_func_calls=[], last_func_call="prev",
                is_last_step=True, cache_salt="run:one")
    internal = "/internal/benchmark/"
    with TestClient(server.app) as client:
        assert client.post(internal + "root-room", json=room).status_code == 401
        assert client.post(internal + "root-room", json=room, headers=header).status_code == 200
        resp = client.post("/v1/chat/completions", json=body, headers={"X-PyPTO-Cache-Namespace": "ns"})
        assert resp.status_code == 200 and "ok" in resp.text
        call = fake.calls[-1][2]["pace_call"]
        assert call.program == "run:p" and call.is_last_step and call.last_call == "prev"
        assert call.namespace == ProgramCall.cache_key("ns", "run:one")
        bad = dict(body, parent_func_calls=None)
        assert client.post("/v1/chat/completions", json=bad).status_code == 400
        bad = dict(body, parent_func_calls=["missing"])
        assert client.post("/v1/chat/completions", json=bad).status_code == 400
        assert client.post("/v1/completions", json={"prompt": "Hi", "stream": stream}).status_code == 200
        assert fake.calls[-1][2]["pace_call"].ephemeral
        assert client.get("/metrics/json").json()["pace"]["ready"]
        assert client.get(internal + "pace").status_code == 401
        details = client.get(internal + "pace", headers=header).json()
        assert details["controller"]["restore_cost_policy"]["unresolved_async_loads"] == 0
        assert "pypto_pace_free_pages" in client.get("/metrics").text
        terminal = {"program_id": "p", "run_id": "run"}
        assert client.post(internal + "program-terminal", json=terminal, headers=header).status_code == 200
        assert client.post(internal + "program-terminal", json=terminal, headers=header).status_code == 409
        assert client.post(internal + "abort-run", json={"run_id": "run"}, headers=header).status_code == 200
        assert client.post("/v1/chat/completions", json=body).status_code == 400
    native = ServingServer(make_engine(policy="native"), "deepseek", GenerateConfig())
    with TestClient(native.app) as client:
        assert client.post("/v1/chat/completions", json=body).status_code == 400
        assert client.post(internal + "root-room", json=room, headers=header).status_code == 404


def test_cli_constructs_a3_policy_and_rejects_drafts_or_pd(tmp_path, capsys, monkeypatch):
    import json
    from pypto_serving.cli.main import build_parser, build_serving_engine_config, main
    monkeypatch.delenv("SCHEDULER_POLICY", raising=False)
    from tests.unit.model.deepseek_v41_a3.test_a3_runner import _v41_checkpoint_meta
    data = dict(_v41_checkpoint_meta(), model_type="deepseek_v41")
    (tmp_path / "config.json").write_text(json.dumps(data))
    args = ["--model", str(tmp_path), "--platform", "a2a3", "--tp", "4", "--dp", "4", "--ep", "16",
            "--devices", ",".join(map(str, range(16))), "--max-model-len", "8192", "--max-num-seqs", "16"]
    parser = build_parser()
    assert build_serving_engine_config(parser.parse_args(args)).scheduler_policy == "native"
    args += ["--scheduler-policy", "pace", "--max-queued-requests", "0", "--queue-timeout-s", "90",
             "--execution-timeout-s", "120", "--kv-admission-budget-tokens", "8192", "--pace-max-stores", "8"]
    args += ["--pace-diagnostics", "--lazy-min-restore-gain-tokens", "256", "--lazy-min-offload-tokens", "513"]
    assert main(args + ["--check-config", "--kv-offload-bytes", "1048576"]) == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["scheduler_policy"] == "pace" and summary["worker_started"] is False
    assert summary["groups"]["c2a"]["partitions"] == 4
    assert summary["groups"]["c1a"]["tokens_per_page"] == 128
    config = build_serving_engine_config(parser.parse_args(args))
    assert config.pace_diagnostics and config.pace_min_gain == 256
    s = AsyncLLMEngine(config, SimpleNamespace(eos_token_id=None, bos_token_id=None)).scheduler
    assert isinstance(s, PaceScheduler) and s.admission_tokens == 8192 and s.min_offload == 513
    assert (s.max_queued, s.queue_timeout_s, s.execution_timeout_s, s.max_stores) == (0, 90, 120, 8)
    for extra in (["--pd-role", "decode"], ["--lazy-min-offload-tokens", "-1"],
                  ["--speculative-config", '{"method":"dspark","num_speculative_tokens":5}']):
        with pytest.raises(ValueError, match="PACE"):
            build_serving_engine_config(parser.parse_args(args + extra))


@pytest.mark.parametrize("stream", [False, True])
def test_v41_tool_call_round_trip_with_pace_restart(stream, monkeypatch):
    """Use the actual HTTP engine, scheduler, detokenizer and V4.1 parser with scripted token IDs."""
    import json
    from collections import deque
    from fastapi.testclient import TestClient
    from pypto_serving.config.types import GenerateConfig
    from pypto_serving.serving.reasoning.deepseek_v4_tools import V41_TOOL_END, V41_TOOL_START
    from pypto_serving.serving.sched.scheduler import SchedulerOutput
    from pypto_serving.serving.server.server import ServingServer
    from tests.unit.serving.reasoning.test_deepseek_v41_tools import v41_invoke
    from tests.unit.serving.server.test_tool_calls import TOOLS, _collect_chat
    from tests.unit.serving.server.test_v41_agent_protocol import _V41ChatTokenizer

    engine = make_engine(asynchronous=stream)
    core = engine.single_core()
    s = core.scheduler
    core.tokenizer = engine.tokenizer = tokenizer = _V41ChatTokenizer()
    s.configure_root_room([], 0)
    free = available(s)
    original_add = s.add_request
    scripts = deque([
        "\n\n" + V41_TOOL_START + "\n" + v41_invoke("lookup", city="Paris") + V41_TOOL_END + "<eos>",
        "Checked.<eos>",
    ])

    def drive(req):
        original_add(req)
        rid = req.request_id
        ids = tokenizer.encode(scripts.popleft())
        for i, token in enumerate(ids):
            finished = []
            if i == len(ids) // 2 and req.pace_call.call == "root":
                s._preempt_request(req, set(), {}, SchedulerOutput())
                finished = [rid]
            batch = submit(s)
            command = core._build_step_command(batch, finished, step_id=i + 1)
            if finished:
                assert command.new_requests[0].initial_output_tokens == i
                assert command.new_requests[0].num_prompt_tokens == req.num_prompt_tokens + i
            core._process_step_output(batch, {rid: [token]})
            if rid not in s.requests:
                break
        ctx = core._request_contexts[rid]
        assert ctx.terminal_output_queued and s.calls["r:p"][req.pace_call.call] is None
        ctx.worker_release_step = 1
        core._acknowledge_worker_frees([rid], 1)
        core._pending_free_ids.clear()

    monkeypatch.setattr(s, "add_request", drive)
    server = ServingServer(engine, "test", GenerateConfig(max_new_tokens=2048))
    messages = [{"role": "user", "content": "Check Paris."}]
    body = dict(messages=messages, tools=TOOLS, thinking=False, stream=stream, job_id="p", cache_salt="r:p")
    with TestClient(server.app) as client:
        response = client.post("/v1/chat/completions", json=dict(body, this_func_call="root", parent_func_calls=[]))
        msg, reason, _ = _collect_chat(response, stream)
        assert reason == "tool_calls" and len(msg["tool_calls"]) == 1
        call = msg["tool_calls"][0]
        assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
        messages.extend([msg, {"role": "tool", "tool_call_id": call["id"], "content": "clear"}])
        response = client.post("/v1/chat/completions",
                               json=dict(body, this_func_call="answer", parent_func_calls=["root"]))
        final, _, _ = _collect_chat(response, stream)
        assert final["content"] == "Checked."
    assert s.counters["event:resumed"] == 1
    s.program_terminal("r", "p")
    drained(s, free)


def test_abort_run_via_real_consumer_drains_only_target_run():
    import asyncio
    from pypto_serving.config.types import GenerateConfig

    async def check():
        engine = make_engine()
        core = engine.single_core()
        s = core.scheduler
        engine.tokenizer.encode = lambda text: [7] * 12
        reqs, consumers = [], []
        for run in ("a", "ab"):
            gen = engine.add_request(run, "prompt", GenerateConfig(), pace_call=ProgramCall.parse("p", "a", [], run))
            reqs.append(gen)
            consumers.append(asyncio.create_task(anext(gen)))
        await asyncio.sleep(0)
        assert set(s.requests) == {"a", "ab"}
        assert await s.abort_run("a", engine.abort_request) == 1
        assert set(s.requests) == {"ab"} and s.aborted_runs == {"a"}
        core._request_contexts["a"].worker_release_done.set()
        assert (await asyncio.wait_for(consumers[0], 1)).finish_reason == "FINISHED_ABORTED"
        with pytest.raises(ValueError, match="terminal"):
            s.add_request(request("again", job="p", salt="a"))
        await s.abort_run("ab", engine.abort_request)
        core._request_contexts["ab"].worker_release_done.set()
        assert (await asyncio.wait_for(consumers[1], 1)).finished
        for gen in reqs:
            await gen.aclose()
        assert not s.context.requests and not s.calls and not core._request_contexts

    asyncio.run(check())


def test_drain_before_isolation_and_protect_unrecoverable_state(monkeypatch):
    s = make_engine(asynchronous=True).scheduler
    s.configure_root_room([], 0)
    req = request("r", job="p", count=9)
    req2 = request("constraint", job="q", count=9)
    req2.constraint_spec = object()
    req3 = request("seed", job="z", count=9)
    req3.temperature, req3.seed = 0.8, 123
    for item in (req, req2, req3):
        s.add_request(item)
    step(s)
    older = submit(s)
    gate = s.controller
    gate.cost.active = True
    gate._set_selected(set(), "test")
    monkeypatch.setattr(gate, "before_schedule", lambda: None)
    draining = submit(s)
    assert {item.request.request_id for item in draining.scheduled_requests} == {"constraint"}
    ack(s, older)
    gate.cost.active = True
    paused = submit(s)
    assert {r.request_id for r in paused.preempted_requests} == {"r", "seed"}
    ack(s, draining)
    ack(s, paused)
    assert req.output_token_ids == [91, 91]
    assert req.num_replay_tokens == 2
    assert s.counters["protected"] >= 2


@pytest.mark.parametrize("asynchronous", [False, True])
def test_ddr_length_filter_preserves_short_device_hits_and_backfills_a_long_chain(asynchronous):
    from pypto_serving.serving.memory.tiering.cache import TieredCache
    from tests.unit.serving.memory.test_cache_offload import Backend, evict
    s = make_engine(asynchronous=asynchronous).scheduler
    s.min_offload = 513
    c = s.kv_cache_manager
    c.tiering = tier = TieredCache(c, Backend(), 200_000)
    free = available(s)
    s.add_request(request("short", 512, count=1))
    step(s)
    assert not tier.tier.pages and not tier.tier.queued
    s.add_request(request("long", 1024, count=1))
    assert step(s)[0][1] == 512
    tier.progress()
    tier.progress()
    assert len(tier.tier.pages) == 8 + 4
    evict(c)
    s.add_request(request("again", 1152, count=1))
    assert submit(s).is_empty and tier.pending
    tier.progress()
    assert step(s)[0][1] == 1024
    tier.progress()
    tier.progress()
    drained(s, free)


def test_ddr_store_limit_reaps_pages_before_launching_more():
    from pypto_serving.serving.memory.tiering.cache import TieredCache
    from tests.unit.serving.memory.test_cache_offload import Backend
    s = make_engine().scheduler
    s.max_stores = 1
    c = s.kv_cache_manager
    c.tiering = tier = TieredCache(c, Backend(), 200_000)
    free = available(s)
    s.add_request(request("fill", count=1))
    step(s)
    tier.progress()
    assert len(tier.tier.inflight) == 1 and tier.tier.queued
    for _ in range(32):
        tier.progress()
        assert len(tier.tier.inflight) <= 1
        if not tier.tier.queued and not tier.tier.inflight:
            break
    assert s.metrics()["ddr"]["stores"] >= 6
    drained(s, free)


def test_preserve_seeded_sampler_on_pause_and_free_on_terminal():
    from queue import Queue
    import torch
    from pypto_serving.config.types import SamplingParams
    from pypto_serving.model.common.executor.sampler import Sampler
    from pypto_serving.serving.sched.scheduler import SchedulerOutput
    from pypto_serving.serving.server.ipc import decode_command, encode_command
    from pypto_serving.serving.server.serving_worker import WorkerProcess

    core = make_engine().single_core()
    s = core.scheduler
    worker = WorkerProcess.__new__(WorkerProcess)
    worker.executor = SimpleNamespace(release_finished_requests=lambda _: None)
    worker._req_cache, worker._last_tokens = {}, {}
    worker.output_queue = Queue()
    worker.sampler, control = Sampler(), Sampler()
    logits = torch.tensor([0.5, 1.5, 0.7, -0.2, 0.8])
    params = SamplingParams(temperature=0.8, top_p=1.0, seed=41)
    req = request("seed", count=4)
    req.seed, req.temperature = 41, 0.8
    s.add_request(req)

    def send(plan, finished):
        cmd = core._build_step_command(plan, finished)
        worker._apply_command_lifecycle(decode_command(encode_command(cmd)))
        return cmd

    for i in range(4):
        if i == 2:
            s._preempt_request(req, set(), {}, SchedulerOutput())
            assert send(SchedulerOutput(), ["seed"]).retain_sampler_ids == ("seed",)
            assert not worker._req_cache and "seed" in worker.sampler._generators
        plan = submit(s)
        send(plan, [])
        token = worker.sampler.sample(logits, params, "seed")
        assert token == control.sample(logits, params, "seed")
        ack(s, plan, token)
    assert not send(SchedulerOutput(), ["seed"]).retain_sampler_ids
    assert not worker.sampler._generators and not worker._req_cache


def test_min_restore_gain_avoids_tiny_ddr_load():
    from pypto_serving.serving.memory.tiering.cache import TieredCache
    from tests.unit.serving.memory.test_cache_offload import Backend, evict
    s = make_engine().scheduler
    s.min_gain = 768
    cache = s.kv_cache_manager
    cache.tiering = tier = TieredCache(cache, Backend(), 200_000)
    s.add_request(request("prime", count=1))
    step(s)
    tier.progress()
    tier.progress()
    evict(cache)
    s.add_request(request("cold", count=1))
    assert step(s)[0][1] == 0
    assert not tier.pending and not tier.loads and tier.tier.counters["loads"] == 0


@pytest.mark.parametrize("concurrency", [32, 64])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_agent_wave_makes_progress_under_enhanced_pressure(concurrency, asynchronous):
    from dataclasses import replace
    s = make_engine(asynchronous=asynchronous, dplb=True).scheduler
    free = available(s)
    s.pace_config = replace(s.pace_config, diagnostics=True, selection_trace=True, running_kv_observe=True)
    s.max_queued = 0
    s.admission_tokens = 8192
    s.configure_root_room([f"r:p{i}" for i in range(concurrency)], 4)
    for i in range(concurrency):
        s.add_request(request(f"root{i}", length=768 + i % 3 * 128, job=f"p{i}", count=2, salt="r", token=i))
    s.now = 4.
    s._release_roots(s.now)
    for t in range(21):
        s.controller.cost.observe(t + 4, 500, 1)
    s.now = 24.1
    assert s.controller.enhancement_active
    completed = set()
    for _ in range(500):
        if not s.has_work():
            break
        plan = submit(s)
        rows = ack(s, plan)
        for row in rows:
            if not row.finished:
                continue
            assert row.request_id not in completed
            completed.add(row.request_id)
            if row.request_id.startswith("root"):
                idx = row.request_id[4:]
                s.add_request(request(f"child{idx}", job=f"p{idx}", count=1, salt="r",
                                      parents=(row.request_id,), token=int(idx)))
            else:
                s.program_terminal("r", f"p{row.request_id[5:]}")
    assert len(completed) == concurrency * 2
    assert s.counters["event:root_release"] == concurrency
    assert s.diagnostics()["controller"]["kv_demand_policy"]["counters"]["isolated_program_entries"] > 0
    drained(s, free)


def test_preserve_full_partition_chunk_and_replay_alignment():
    s = make_engine().scheduler
    s.configure_root_room([], 0)
    assert s.context.decoupled_decode_budget and s.context.prefill_token_budget == 4096
    req = request("big", 6144, job="p")
    s.add_request(req)
    assert s._limit_scheduled_tokens(req, 2048) == 0
    assert s._limit_scheduled_tokens(req, 4096) == 4096
    req.output_token_ids = [91] * 800
    req.num_replay_tokens = 800
    assert s._limit_scheduled_tokens(req, 400, computed=6272) == 384
    s.abort_request("big")


def test_minimum_physical_capacity_checked_per_partition():
    s = make_engine().scheduler
    s.configure_root_room([], 0)
    s.kv_cache_manager._group_pools["c2a"].blocks_per_partition = 2
    with pytest.raises(ValueError, match="single-partition"):
        s.add_request(request("impossible", 641))
    assert not s.requests and not s.context.requests and not s.calls


def test_per_program_limit_does_not_wait_on_preempted_work():
    from pypto_serving.serving.sched.scheduler import SchedulerOutput
    s = make_engine().scheduler
    s.configure_root_room([], 0)
    s.queue_timeout_s = 1
    s.path_state.max_inflight_per_program = 1
    req = request("r", job="p")
    s.add_request(req)
    step(s)
    s._preempt_request(req, set(), {}, SchedulerOutput())
    s.now = 5
    s.add_request(request("q", job="p", count=1))
    assert [row[0] for row in step(s)] == ["r"]
    assert [row[0] for row in step(s)] == ["q"]
    s.program_terminal("run", "p")
