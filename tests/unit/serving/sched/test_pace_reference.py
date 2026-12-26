# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU decision traces measured against the native PACE controller in Qwen PR #12.

Only the clock, request and cache occupancy are synthetic. The default profile,
dispatch feedback, demand calculation and policy transitions run in this tree.
"""

from types import SimpleNamespace

from pypto_serving.serving.pace.events import Completion, Dispatch
from pypto_serving.serving.pace.pathwait import PathWaitPolicyState
from pypto_serving.serving.pace.policy.restore_cost_gate import RestoreCostGate
from pypto_serving.serving.pace.settings import PaceConfig


def paths(config):
    return PathWaitPolicyState(
        max_inflight_per_program=config.max_inflight_per_program,
        descendant_force_ratio=config.pathwait.descendant_force_ratio,
        root_deadline_s=config.root_deadline_s,
    )


def controller():
    config = PaceConfig()
    cache = SimpleNamespace(
        block_size=128, capacity_blocks=100, gate_capacity_blocks=100, free_blocks=0,
        enable_caching=False, assigned_block_ids=lambda rid: (),
    )
    # One output per second keeps demand at 95 blocks throughout each trace.
    req = SimpleNamespace(
        request_id="d", job_id="p", is_finished=lambda: False, status=SimpleNamespace(name="RUNNING"),
        num_prompt_tokens=94 * 128, num_preemptions=0,
    )
    context = SimpleNamespace(
        pace_config=config, cache=cache, requests={"d": req}, running=[],
        _pathwait_state=paths(config), _aps_waiting_admission_stop_reason=None, now=0,
    )
    return RestoreCostGate(context, lambda *args, **kwargs: None, config.pathwait, clock=lambda: context.now)


def observe(gate, second, *, used=100, restored=0):
    gate.scheduler.cache.free_blocks = 100 - used
    gate.scheduler.now = second
    req = gate.scheduler.requests["d"]
    req.num_output_tokens = second + 1
    req.num_tokens = req.num_prompt_tokens + req.num_output_tokens
    output = Dispatch({"d": 1}, {"d": req.num_tokens - 1}, restored_tokens=restored)
    gate.after_schedule(output)
    gate.observe_model_step(output, Completion(accepted_tokens={"d": (1,)}))


def test_restore_cost_window_and_adaptive_exit():
    gate = controller()
    for t in range(100):
        observe(gate, t, restored=41 if t <= 20 or t >= 79 else 0)
        # The raw alarm clears before sustained recovery allows an exit.
        assert gate.cost.active == (20 <= t < 38 or t >= 98)
        assert gate.enhancement_active == (20 <= t < 78 or t >= 98)
        if t == 9:
            assert gate.cost.last["ratio"] is None
        if t == 10:
            assert gate.cost.last["ratio"] == 41 and gate.cost.candidate == "enable"
        if t == 28:
            assert gate.cost.last["ratio"] == 8.2 and gate.cost.candidate == "disable"
        if t == 38:
            assert gate.exit_guard.last["required_confirmation_s"] == 50
    assert gate.exit_guard.last["required_confirmation_s"] == 100


def test_kv_utilization_gamma_steps_and_recovery():
    gate = controller()
    for t in range(106):
        used = 70 if t <= 21 or t >= 95 else 85 if t <= 43 else 97
        observe(gate, t, used=used)
        kv = gate.kv_util
        assert kv.active == gate.enhancement_active == (10 <= t < 94 or t >= 105)
        assert kv.gamma_stopped == (43 <= t < 94)
        if 21 <= t < 32:
            assert (gate.hysteresis_low, gate.gamma) == (1.0, 1.1)
        elif 32 <= t < 94:
            assert (gate.hysteresis_low, gate.gamma) == (1.1, 1.2)
        else:
            assert (gate.hysteresis_low, gate.gamma) == (0.9, 1.0)
        if t == 10:
            assert kv.demand_blocks == 95 and kv.exit_confirmation_s == 50
        if t == 43:
            assert kv.last_gamma_trial["verdict"] == "no_increase"
    assert gate.kv_util.exit_confirmation_s == 100


def test_path_wait_join_force_boundary_and_resume_order():
    state = paths(PaceConfig())

    def add(name, arrival, parents=()):
        return state.register(request_id=name, program_id="p", func_call=name,
                              parent_frontier=parents, arrival_time=arrival)

    add("old", 0)
    add("a", 0)
    add("b", 0)
    state.enter_running("a", 8)
    state.finish("a", 10)
    state.enter_running("b", 14)
    state.finish("b", 18)
    join = add("join", 20, ("b", "a", "a"))
    # Include the wait for the join on both branches, then take the minimum.
    assert join.parent_path_wait_s == min(8 + 10, 14 + 2)
    assert state.waiting_ratio("join", 20) == 0.8
    assert state.waiting_tier("join", 20) == 3
    assert state.waiting_ratio("join", 21) == 17 / 21
    assert state.forced_kind("join", 21) == "descendant_ratio"

    add("decode", 21)
    add("prefill", 21)
    state.enter_running("decode", 22)
    state.enter_running("prefill", 22)
    state.preempt("prefill", 23, was_decode=False)
    state.preempt("decode", 24, was_decode=True)
    add("long", 29)
    add("short", 29)
    remaining = {"short": 32, "long": 128, "join": 8, "old": 4096, "prefill": 64, "decode": 64}
    order = sorted(remaining, key=lambda rid: state.waiting_key(rid, 30, remaining_uncached_prefill=remaining[rid]))
    assert order == ["decode", "prefill", "old", "join", "short", "long"]
    state.enter_running("decode", 30)
    assert state.finish("decode", 31) == 7
