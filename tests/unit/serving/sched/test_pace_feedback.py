# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU regressions at the boundary between PACE decisions and A3 scheduling."""

from collections import Counter
from dataclasses import replace

import pytest

from pypto_serving.serving.memory.tiering.cache import TieredCache
from pypto_serving.serving.sched.scheduler import RequestStatus, SchedulerOutput
from tests.unit.serving.memory.test_cache_offload import Backend, evict
from tests.unit.serving.sched.test_pace_a3 import (
    ack, available, drained, make_engine, request, step, submit,
)


def complete(s, plan, seconds):
    s.now += seconds
    outputs = {}
    for row in plan.scheduled_requests:
        final = row.num_computed_tokens + row.num_new_tokens >= row.request.num_prefill_tokens
        outputs[row.request.request_id] = [91] if final else []
    s.update_from_output(plan, outputs)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_prefill_delay_is_charged_to_ready_decoders(asynchronous, monkeypatch):
    s = make_engine(asynchronous=asynchronous).scheduler
    s.config = replace(s.config, long_prefill_token_threshold=512)
    s.configure_root_room([], 0)
    s.add_request(request("decoder", 128, count=64))
    complete(s, submit(s), 0)
    s.add_request(request("long", 7900))
    speed = s.controller.speed
    chunks = []
    original = speed.context_model.predict

    def predict(start, remaining, chunk, *args):
        chunks.append(chunk)
        return original(start, remaining, chunk, *args)

    monkeypatch.setattr(speed.context_model, "predict", predict)
    for i in range(9):
        plan = submit(s)
        assert bool(plan.num_decode_tokens) == (i % 2 == 0)
        complete(s, plan, 1.92 if plan.num_prefill_tokens else 0.08)
    assert speed.last["speed_decode"] == pytest.approx(0.5)
    assert speed.last["decode_request_seconds"] == pytest.approx(2.)
    assert speed.active and speed.last["predicted_remaining_s"] > 10
    assert chunks and set(chunks) == {512}


@pytest.mark.parametrize("kind", ["cancel", "hold", "only_prefill"])
def test_prefill_without_a_live_decoder_is_not_slow_decode(kind):
    s = make_engine(asynchronous=True).scheduler
    s.config = replace(s.config, long_prefill_token_threshold=512)
    if kind != "only_prefill":
        r = request("d", 128, count=8)
        s.add_request(r)
        complete(s, submit(s), 0)
        if kind == "hold":
            r.scheduling_held = True
    s.add_request(request("long", 7900))
    plan = submit(s)
    if plan.num_decode_tokens:
        complete(s, plan, .1)
        plan = submit(s)
    assert plan.num_prefill_tokens
    if kind == "cancel":
        s.abort_request("d")
    complete(s, plan, 3)
    complete(s, submit(s), 3)
    assert s.controller.speed.last["speed_decode"] is None
    assert not s.controller.speed.active


@pytest.mark.parametrize("status", [
    RequestStatus.FINISHED_STOP, RequestStatus.FINISHED_LENGTH, RequestStatus.FINISHED_EOS,
    RequestStatus.FINISHED_ABORTED,
])
@pytest.mark.parametrize("cleanup", ["reconcile", "forget"])
def test_risk_terminal_status(status, cleanup):
    s = make_engine().scheduler
    s.configure_root_room([], 0)
    r = request("x", 512, job="a", count=1)
    s.add_request(r)
    submit(s)
    gate = s.controller
    gate.speed.targets["x"] = 0
    gate.prefill_risk.remember_targets(gate, s.now)
    assert gate.prefill_risk.rows
    r.status = status
    if cleanup == "reconcile":
        gate.prefill_risk.reconcile(gate, s.now)
    else:
        gate.prefill_risk.forget(gate, "x", s.now)
    if status is RequestStatus.FINISHED_ABORTED:
        row = gate.prefill_risk.rows["run:a", "x"]
        assert row["paused"] and row["request"] is None
    else:
        assert not gate.prefill_risk.rows


def test_last_prefill_can_complete_a_marked_call_before_reconcile():
    s = make_engine().scheduler
    s.configure_root_room([], 0)
    s.add_request(request("x", 512, job="a", count=1))
    plan = submit(s)
    gate = s.controller
    gate.speed.targets["x"] = 0
    gate.prefill_risk.remember_targets(gate, s.now)
    ack(s, plan)
    assert not gate.prefill_risk.rows
    assert s.calls["run:a"]["x"] == "done"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("length", [4300, 8100])
def test_resumed_prefill_counts_only_new_prompt_after_window_replay(asynchronous, length, monkeypatch):
    s = make_engine(asynchronous=asynchronous).scheduler
    s.configure_root_room([], 0)
    req = request("x", length, job="a", count=3)
    s.add_request(req)
    complete(s, submit(s), .1)
    gate = s.controller
    speed = gate.speed
    assert speed.confirmed["x"][1:] == (0, 4096)

    # Force a marked partial prefill through the real pause and resume paths.
    speed.targets["x"] = 0
    gate.prefill_risk.remember_targets(gate, s.now)
    with monkeypatch.context() as m:
        m.setattr(gate, "before_schedule", lambda: None)
        gate.cost.active = True
        gate._set_selected(set(), "test")
        assert submit(s).preempted_requests == [req]
        gate.cost.active = False
        gate._set_selected({"run:a"}, "test")
        plan = submit(s)

    row, = plan.scheduled_requests
    assert row.num_computed_tokens == 4096 - 128
    end = row.num_computed_tokens + row.num_new_tokens
    assert speed.targets == {"x": 1}
    assert speed.confirmed["x"][1:] == (0, 4096)
    complete(s, plan, speed.config.window_s)
    assert speed.confirmed["x"][1:] == (1, end)
    assert speed.last["decode_tokens"] == 0
    assert speed.last["prefill_tokens_per_s"] == (end - 4096) / speed.config.window_s
    if length > end:
        assert speed.partial["x"]["remaining"] == length - end
        assert speed.active and speed.targets == {"x": 1}
        complete(s, submit(s), .1)
    assert req.output_token_ids == [91]
    assert not speed.active and not speed.targets and not speed.partial
    assert not gate.prefill_risk.rows


@pytest.mark.parametrize("generated", [False, True])
def test_pure_replay_does_not_count_as_new_prompt_or_decode(generated):
    s = make_engine(asynchronous=True, prefix=False).scheduler
    req = request("r", 768 if generated else 6100, count=5)
    s.add_request(req)
    complete(s, submit(s), .1)
    if generated:
        complete(s, submit(s), .1)
    speed = s.controller.speed
    confirmed = speed.confirmed["r"]
    s._preempt_request(req, set(), {}, SchedulerOutput())
    replay = submit(s)
    assert replay.num_prefill_tokens == (770 if generated else 4096)
    complete(s, replay, speed.config.window_s)
    assert speed.confirmed["r"] == confirmed
    assert speed.last["prefill_tokens_per_s"] == speed.last["decode_tokens"] == 0


def test_probe_survives_hot_partition_deferral():
    s = make_engine(slots=4).scheduler
    s.configure_root_room([], 0)
    s.add_request(request("hot", job="a", count=10))
    step(s)
    s.add_request(request("cold", job="b", count=1))
    step(s)
    gate = s.controller
    gate._set_selected({"run:a"}, "test")
    assert gate._start_restore_probe("test", candidate="run:b") == "run:b"
    assert submit(s).is_empty and s.counters["prefix_deferrals"] == 1
    assert s.context._aps_waiting_admission_stop_reason is None
    assert not gate._last_native_full and gate.pending_probe_program == "run:b"
    step(s)
    assert step(s)[0][0] == "cold"
    assert gate.pending_probe_program is None


@pytest.mark.parametrize("dplb", [False, True])
def test_hot_prefix_waits_one_turn_for_partition_token_budget(dplb):
    s = make_engine(dplb=dplb).scheduler
    s.add_request(request("prime", count=1))
    prime, = step(s)
    s.config = replace(s.config, max_num_scheduled_tokens_per_partition=384)
    for rid in ("one", "two"):
        s.add_request(request(rid, count=1))
    first, = step(s)
    assert not s.controller._last_native_full
    second, = step(s)
    assert first[1:] == second[1:] == (512, 384, 384, prime[-1])
    assert s.counters["prefix_deferrals"] == 1
    assert s.counters["prefix_skipped_tokens"] == 768
    assert not s.counters["cold_fallbacks"]


def test_partition_budget_and_true_capacity_have_different_feedback(monkeypatch):
    s = make_engine().scheduler
    s.configure_root_room([], 0)
    s.config = replace(s.config, max_num_scheduled_tokens_per_partition=4096)
    for i in range(4):
        s.add_request(request(str(i), 512, token=200+i, count=1))
    s.add_request(request("long", 6144, count=1))
    assert len(step(s)) == 4
    assert s.context._aps_waiting_admission_stop_reason is None
    monkeypatch.setattr(s.kv_cache_manager, "can_ensure_group_blocks", lambda *a, **k: False)
    assert submit(s).is_empty
    assert s.context._aps_waiting_admission_stop_reason == "kv_allocation"
    assert s.controller._last_native_full


def test_empty_decode_turn_does_not_report_kv_failure(monkeypatch):
    s = make_engine().scheduler
    s.add_request(request("d", count=5))
    step(s)
    s.add_request(request("p", count=1))
    monkeypatch.setattr(s.controller, "preempt_isolated_running", lambda now: s.draining.add("d"))
    assert submit(s).is_empty
    assert not s.controller._last_native_full
    assert s.context._aps_waiting_admission_stop_reason is None


def test_equal_prefix_reranked_without_page_allocation():
    s = make_engine(dplb=True).scheduler
    s.configure_root_room([], 0)
    for name in ("a", "b"):
        s.add_request(request(name, job=name, count=1))
    a, b = step(s)
    cache = s.kv_cache_manager
    cache.ensure_group_blocks("u", 900, partition=a[-1])
    cache.ensure_group_blocks("v", 901, partition=b[-1])
    req = request("w", job="w")
    s.add_request(req)
    view = s.context.cache
    assert view.resident(req)[-1] == b[-1]
    old = s.controller._read_demand({"run:w"}).by_program["run:w"]
    free = available(s)
    cache.ensure_group_blocks("u", 902, partition=a[-1])
    assert available(s) == free and view.resident(req)[-1] == a[-1]
    new = s.controller._read_demand({"run:w"}).by_program["run:w"]
    assert new != old and new == set(view.lookup_prefix_block_ids(req, 767))
    expected = 1 - min(cache.group_num_free_blocks("c1a", p) for p in range(4)) / view.pool.blocks_per_partition
    assert s.metrics()["max_partition_usage"] == pytest.approx(expected)


def test_partition_load_charges_confirmed_generated_history_on_replay():
    s = make_engine(dplb=True, prefix=False).scheduler
    r = request("x", 128, count=6000)
    s.add_request(r)
    step(s)
    r.output_token_ids = [91] * 5000
    s._preempt_request(r, set(), {}, SchedulerOutput())
    row, = submit(s).scheduled_requests
    assert row.num_new_tokens == 4096
    assert list(s.kv_cache_manager.iter_group_load()) == [("x", row.cache_partition, 5128)]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_passive_pressure_protects_older_request_and_drains_descendant(asynchronous, monkeypatch):
    s = make_engine(asynchronous=asynchronous).scheduler
    s.configure_root_room([], 0)
    free = available(s)
    s.add_request(request("parent", 512, job="p", count=1, token=99))
    s.now = 10
    step(s)
    older = request("older", job="early", count=440)
    s.add_request(older)
    step(s)
    child = request("child", job="p", parents=("parent",), count=420)
    s.add_request(child)
    # The new child inherits ten seconds of path wait. That gives it a
    # forced waiting tier, not permission to evict an older running peer.
    assert s.path_state.waiting_tier("child", s.now) == 2
    step(s)
    step(s)
    assert older.cache_partition == child.cache_partition
    assert s._preempt_lowest_priority(child, set(), {}, SchedulerOutput()) is None
    # Include a complete generated history page and the 128-token replay
    # margin. Only confirmed tokens may be used when making the checkpoint.
    for _ in range(384):
        complete(s, submit(s), .001)
    if asynchronous:
        inflight = submit(s)
    original = s._try_allocate_request_blocks

    def allocate(r, n, *args, **kwargs):
        if r is older and child in s.running:
            return False
        return original(r, n, *args, **kwargs)

    monkeypatch.setattr(s, "_try_allocate_request_blocks", allocate)
    plan = submit(s)
    if asynchronous:
        assert not plan.preempted_requests and "child" in s.draining
        assert s.outstanding["child"] > 0
        assert not s.counters["history_checkpoints"]
        ack(s, inflight)
        if not plan.is_empty:
            ack(s, plan)
        assert not s.outstanding["child"]
        plan = submit(s)
    assert plan.preempted_requests == [child]
    assert [r.request for r in plan.scheduled_requests] == [older]
    assert child.num_replay_tokens == len(child.output_token_ids) >= 385
    assert s.counters["history_checkpoints"] == 1
    assert child.group_checkpoint_boundary == 1024
    ack(s, plan)
    step(s)
    assert child in s.running
    assert s._preempt_lowest_priority(child, set(), {}, SchedulerOutput()) is None
    s.abort_request("older")
    s.abort_request("child")
    drained(s, free)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_prefer_acked_younger_peer_and_break_ties_by_ingress(asynchronous):
    s = make_engine(asynchronous=asynchronous).scheduler
    s.configure_root_room([], 0)
    free = available(s)
    # Simulate a coarse clock. ID sort order is deliberately reversed.
    first, second, third = (request(rid, count=10) for rid in ("z", "y", "x"))
    for req in (first, second, third):
        req.arrival_time = 1.
    s.add_request(first)
    step(s)
    s.add_request(second)
    s.add_request(third)
    step(s)
    step(s)
    assert first.cache_partition == second.cache_partition == third.cache_partition
    assert s._preempt_lowest_priority(third, set(), {}, SchedulerOutput()) is None
    if asynchronous:
        second.scheduling_held = True
        inflight = submit(s)
        second.scheduling_held = False
        assert s.outstanding["x"] and not s.outstanding["y"]
    result = s._preempt_lowest_priority(first, set(), {}, SchedulerOutput())
    assert result["request"] is (second if asynchronous else third)
    assert not s.draining
    if asynchronous:
        ack(s, inflight)
    for req in (first, second, third):
        s.abort_request(req.request_id)
    drained(s, free)


def test_delayed_root_keeps_arrival_protection_after_late_release():
    s = make_engine().scheduler
    s.configure_root_room(["run:root"], 4)
    older = request("z", job="root", count=8)
    later = request("a", job="other", count=8)
    older.arrival_time = later.arrival_time = 1.
    s.add_request(older)
    s.add_request(later)
    assert step(s)[0][0] == "a"
    s.now = 4
    step(s)
    step(s)
    assert older.cache_partition == later.cache_partition
    assert s._preempt_lowest_priority(later, set(), {}, SchedulerOutput()) is None
    assert s._preempt_lowest_priority(older, set(), {}, SchedulerOutput())["request"] is later


def test_passive_preemption_never_crosses_partitions_or_takes_a_held_request():
    s = make_engine().scheduler
    s.configure_root_room([], 0)
    first, other = request("a", count=10), request("b", count=10, token=99)
    s.add_request(first)
    s.add_request(other)
    step(s)
    assert first.cache_partition != other.cache_partition
    assert s._preempt_lowest_priority(first, set(), {}, SchedulerOutput()) is None
    held = request("z", count=10)
    s.add_request(held)
    step(s)
    step(s)
    assert held.cache_partition == first.cache_partition
    held.scheduling_held = True
    assert s._preempt_lowest_priority(first, set(), {}, SchedulerOutput()) is None
    held.scheduling_held = False
    held.constraint_spec = object()
    assert s._preempt_lowest_priority(first, set(), {}, SchedulerOutput()) is None


def finish_loads(tier, backend):
    for future in backend.waiting:
        future.set_result(dict(bytes=1, stopped=True, native_completed=True))
    backend.hold = False
    tier.progress()


def start_loads(s, readers):
    cache = s.kv_cache_manager
    backend = Backend()
    cache.tiering = tier = TieredCache(cache, backend, 200_000)
    s.configure_root_room([], 0)
    s.add_request(request("parent", 512, job="p", token=8, count=1))
    s.now = 10
    step(s)
    s.add_request(request("prime", job="prime", count=1))
    step(s)
    tier.progress()
    tier.progress()
    evict(cache)
    backend.hold = True
    for i in range(readers):
        s.add_request(request(f"low{i}", job=f"x{i}", count=1))
    assert submit(s).is_empty
    return tier, backend


@pytest.mark.parametrize("dplb", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_shared_ddr_readers_do_not_block_a_ready_child(asynchronous, dplb):
    s = make_engine(asynchronous=asynchronous, dplb=dplb).scheduler
    free = available(s)
    tier, backend = start_loads(s, 16)
    assert Counter(r.partition for r in tier.pending.values()) == {i: 4 for i in range(4)}
    assert len(tier.loads) == 4 * 6
    s.add_request(request("child", 640, job="p", parents=("parent",), token=100, count=1))
    assert [row[0] for row in step(s)] == ["child"]
    assert len(tier.pending) == 16
    finish_loads(tier, backend)
    rows = step(s)
    assert len(rows) == 16 and all(row[1:4] == (512, 384, 384) for row in rows)
    assert s.counters["prefix_skipped_tokens"] == 16 * 384
    assert s.counters["restore_requested_prefix_tokens"] == 16 * 512
    tier.progress()
    tier.progress()
    drained(s, free)


def test_deferred_ddr_reader_is_not_reported_as_kv_failure():
    s = make_engine(slots=4).scheduler
    tier, backend = start_loads(s, 5)
    assert len(tier.pending) == 4
    assert s.counters["restore_deferrals"] == 1
    assert not s.controller._last_native_full
    finish_loads(tier, backend)
    for _ in range(4):
        if s.has_work():
            step(s)
        tier.progress()
    assert not s.has_work()


@pytest.mark.parametrize("dplb", [False, True])
def test_lost_host_only_prefix_is_visible_on_skipped_restore(monkeypatch, dplb):
    from pypto_serving.serving.memory.kv_cache import KVCacheCapacityError
    s = make_engine(dplb=dplb).scheduler
    cache = s.kv_cache_manager
    free = available(s)
    cache.tiering = tier = TieredCache(cache, Backend(), 200_000)
    s.add_request(request("warm", count=1))
    step(s)
    tier.progress()
    tier.progress()
    evict(cache)

    def reject(*args, **kwargs):
        raise KVCacheCapacityError("cannot reserve the LOAD target")

    monkeypatch.setattr(cache, "reserve_group_restore_pages", reject)
    s.add_request(request("cold", count=1))
    assert step(s)[0][1] == 0
    assert not tier.pending and not tier.loads
    assert not s.counters["restore_requests"] and not s.counters["restored_prefix_gain_tokens"]
    assert s.counters["cold_fallbacks"] == 1 and s.counters["lost_prefix_tokens"] == 512
    tier.progress()
    tier.progress()
    drained(s, free)


def test_lost_host_only_prefix_is_visible_after_destination_becomes_busy():
    s = make_engine(slots=4).scheduler
    tier, backend = start_loads(s, 1)
    cache = s.kv_cache_manager
    owner = tier.pending["low0"].partition
    cache.ensure_group_blocks("occupied", 128, partition=owner)
    finish_loads(tier, backend)
    row, = step(s)
    assert row[-1] != owner and row[1] == 0
    assert s.counters["cold_fallbacks"] == 1 and s.counters["lost_prefix_tokens"] == 512
    assert not s.counters["restored_prefix_gain_tokens"]
    cache.release_all_group_requests("occupied")


def test_room_compacts_released_ids_while_other_programs_remain_live():
    s = make_engine().scheduler
    s.add_request(request("long_lived", job="live", count=1))
    for i in range(20):
        name = str(i)
        s.add_request(request(name, job=name, count=1))
        s.now += 4
        step(s)
        s.program_terminal("run", name)
        room = s.context._aps_root_waiting_room
        index = s.controller._batch_kv_priority
        assert room.programs == {"run:live"}
        assert not room.records and not room.batches
        assert index.processed_batches == i + 1
        assert index.program_batches == {"run:live": 1}
        assert set(index.batch_start_s) == {1}
    s.program_terminal("run", "live")
    assert not index.batch_members and not index.batch_start_s and not room.programs


@pytest.mark.parametrize("timeout", [True, False])
def test_unreleased_root_removal_keeps_the_admission_whitelist(timeout):
    s = make_engine().scheduler
    s.configure_root_room(["run:a"], 4)
    s.add_request(request("x", job="a"))
    room = s.context._aps_root_waiting_room
    if timeout:
        s.queue_timeout_s = 1
        s.now = 2
        assert s.schedule().rejected_requests == {"x": "queue_timeout"}
    else:
        s.abort_request("x")
    assert not room.records and not room.pending and not room.programs
    s.add_request(request("second", job="a"))
    assert "second" in room.pending
    s.abort_request("second")
    s.program_terminal("run", "a")
    assert not s.calls
