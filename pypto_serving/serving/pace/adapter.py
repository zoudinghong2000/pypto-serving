# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Integrate the PACE controller with the V4.1 A3 scheduler on its event loop."""

import math
import time
import uuid
from collections import Counter, defaultdict, deque
from dataclasses import replace
from itertools import count
from types import SimpleNamespace

from ..sched.scheduler import RequestStatus, Scheduler
from .bridge import PolicyContext, ProgramCall, RequestView
from .events import Completion, Dispatch
from .pathwait import PathWaitPolicyState
from .policy.restore_cost_gate import RestoreCostGate
from .settings import PaceConfig, policy_identity


def validate_limits(max_queued, queue_timeout_s, execution_timeout_s, admission_tokens, max_stores, min_gain,
                    min_offload=0):
    if (min(max_queued, max_stores, admission_tokens, min_gain, min_offload) < 0 or admission_tokens % 128
            or any(not math.isfinite(t) or t < 0 for t in (queue_timeout_s, execution_timeout_s))):
        raise ValueError("Invalid PACE capacity, alignment or timeout")


class PaceQueueFull(ValueError):
    """The configured initial admission queue is full."""


class PaceScheduler(Scheduler):
    policy_name = "pace"

    def __init__(self, config, kv_cache_manager, *, pace_config=None, clock=time.monotonic,
                 max_queued=64, queue_timeout_s=0.0, execution_timeout_s=0.0,
                 admission_tokens=0, max_stores=0, min_gain=0, min_offload=0):
        # Avoid starting a long prefill in the leftover tail of another
        # request's partition budget. Native alignment still governs each chunk.
        super().__init__(replace(config, preserve_prefill_chunks=True), kv_cache_manager)
        if config.num_speculative_tokens or config.stop_after_prefill:
            raise ValueError("PACE requires non-speculative mixed serving")
        validate_limits(max_queued, queue_timeout_s, execution_timeout_s, admission_tokens, max_stores, min_gain,
                        min_offload)
        self.min_offload = min_offload
        self.min_gain = min_gain
        self.max_queued, self.max_stores = max_queued, max_stores
        self.queue_timeout_s, self.execution_timeout_s = queue_timeout_s, execution_timeout_s
        self.admission_tokens = admission_tokens
        self.clock = clock
        self.pace_config = pace_config or PaceConfig()
        self.demand_cache_enabled = True
        self.path_state = PathWaitPolicyState(
            max_inflight_per_program=self.pace_config.max_inflight_per_program,
            descendant_force_ratio=self.pace_config.pathwait.descendant_force_ratio,
            root_deadline_s=self.pace_config.root_deadline_s,
        )
        self.controller = self.context = self.identity = self.policy_state = None
        self.calls, self.dispatches, self.batch_by_row, self.projected_frontiers = {}, {}, {}, {}
        self.terminal_programs, self.aborted_runs, self.draining = set(), set(), set()
        self._pressure_drains = set()
        self._ingress_order = count()
        self.outstanding, self.counters = Counter(), Counter()
        self._step_output = None

    def _initialize(self):
        # Worker-reported capacities supersede the provisional serving configuration.
        if self.context is not None:
            return
        manager = self.kv_cache_manager
        if set(manager.group_names) != {"c1a", "c2a", "window"}:
            raise RuntimeError("PACE requires initialized V4.1 A3 cache pools")
        self.identity = policy_identity(self.pace_config, host_cache=manager.tiering is not None)
        self.context = PolicyContext(self)
        self.context.cache.min_gain = self.min_gain
        if self.admission_tokens:
            self.context.cache.gate_capacity_blocks = min(
                self.context.cache.capacity_blocks, self.admission_tokens // self.context.cache.block_size,
            )
        if manager.tiering is not None:
            manager.tiering.tier.store_limit = self.max_stores
            manager.tiering.min_offload_tokens = self.min_offload
            manager.tiering.on_restore_match = self._remember_restore_match
        self.controller = RestoreCostGate(self.context, self._emit, self.pace_config.pathwait, clock=self.clock)
        self.context._aps_waiting_pool_gate = self.controller

    def _emit(self, event=None, *args, **kwargs):
        if isinstance(event, str):
            self._increment("policy:" + event)

    def _increment(self, key, value=1):
        self.counters[key] += value

    def validate_call(self, call):
        if not isinstance(call, ProgramCall):
            raise ValueError("Invalid PACE call")
        if self.max_queued and len(self.waiting) >= self.max_queued:
            raise PaceQueueFull("PACE request queue is full")
        if call.ephemeral:
            return
        if call.run in self.aborted_runs or call.program in self.terminal_programs:
            raise ValueError("PACE Program is already terminal")
        calls = self.calls.get(call.program, {})
        if call.call in calls:
            raise ValueError("Duplicate PACE call")
        if any(calls.get(parent) != "done" for parent in call.parents):
            raise ValueError("PACE parent frontier is not causally complete")

    def add_request(self, request):
        self._initialize()
        rid = request.request_id
        if rid in self.context.requests:
            raise ValueError("Duplicate PACE request ID")
        call = request.pace_call or ProgramCall.ordinary(rid)
        self.validate_call(call)
        request.pace_call = call
        request.cache_namespace = call.namespace
        view = RequestView(self, request, next(self._ingress_order))
        limits = (pool.blocks_per_partition * pool.spec.spec.token_capacity
                  for pool in self.kv_cache_manager._group_pools.values() if pool.spec.sliding_window is None)
        peak = min(self.config.max_seq_len, request.num_prompt_tokens + request.max_new_tokens) - 1
        if peak > min(limits):
            raise ValueError("Request exceeds single-partition physical KV capacity")
        super().add_request(request)
        self.calls.setdefault(call.program, {})[call.call] = None
        self.context.requests[request.request_id] = view
        now = self.clock()
        room = self.context._aps_root_waiting_room
        if (not call.ephemeral and not call.parents and room.interval_s > 0
                and (room.whitelist is None or call.program in room.whitelist)):
            if room.anchor is None:
                room.anchor = now
            deadline = room.anchor + (math.floor((now - room.anchor) / room.interval_s) + 1) * room.interval_s
            room.pending[view.request_id] = (view, deadline)
            room.records[view.request_id] = dict(program_id=view.job_id, ingress_s=now, release_s=None,
                                                 batch=None, deadline_s=deadline)
            self._increment("event:root_pool")
        else:
            self._release(view, now)

    def _release(self, view, now):
        call = view.raw.pace_call
        self.path_state.register(request_id=view.request_id, program_id=view.job_id, func_call=call.call,
                                 parent_frontier=call.parents, arrival_time=now)
        self.context.waiting.add_request(view)
        self.controller.on_arrival(view)

    def _root_batch_index(self):
        restore = self.controller._batch_kv_restore
        return restore.batches if restore is not None else self.controller._batch_kv_priority

    def _release_roots(self, now):
        room = self.context._aps_root_waiting_room
        due = [(rid, view, deadline) for rid, (view, deadline) in room.pending.items() if deadline <= now]
        if not due:
            return
        batch = room.batch_offset + 1
        room.batches.append(dict(batch=batch, deadline_s=min(item[2] for item in due),
                                 release_s=now, requests=[rid for rid, _, _ in due]))
        for rid, view, _ in due:
            del room.pending[rid]
            room.programs.add(view.job_id)
            record = room.records[rid]
            record.update(batch=batch, release_s=now)
            self._increment("event:root_release")
            self._release(view, now)
        # Materialize the per-program index once, then discard consumed request
        # IDs. Keep batch numbers monotonic even when all earlier roots retire.
        index = self._root_batch_index()
        if index is not None:
            index.refresh()
        for rid, _, _ in due:
            del room.records[rid]
        room.batches.clear()
        room.batch_offset = batch

    def configure_root_room(self, programs, interval_s):
        self._initialize()
        if not isinstance(programs, list) or any(not isinstance(p, str) or not p for p in programs):
            raise ValueError("A formal Program whitelist is required")
        if type(interval_s) not in (int, float) or not math.isfinite(interval_s) or interval_s < 0:
            raise ValueError("Invalid root room interval")
        if interval_s and not programs:
            raise ValueError("A formal Program whitelist is required")
        if self.context.requests or self.controller.program_order:
            raise ValueError("Root room configuration requires terminal Programs and drained requests")
        self.context._aps_root_waiting_room = SimpleNamespace(
            pending={}, records={}, batches=[], programs=set(), batch_offset=0,
            interval_s=float(interval_s), anchor=None, whitelist=frozenset(programs))

    def program_terminal(self, run, program):
        self._initialize()
        pid = f"{run}:{program}"
        if pid in self.terminal_programs or run in self.aborted_runs:
            raise ValueError("Duplicate PACE Program terminal")
        live = [v for v in self.context.requests.values() if v.job_id == pid]
        if any(v.terminal is None for v in live):
            raise ValueError("PACE Program still has active requests")
        self.terminal_programs.add(pid)
        if not live:
            self._retire_program(pid)

    def _retire_program(self, pid):
        self.controller.on_lifecycle(dict(program_id=pid, operation="program_terminal",
                                          event_id=pid + ":terminal", schema="aps-kv-state-lifecycle-v1"))
        self.path_state.program_terminal(pid)
        self.path_state.program_arrival.pop(pid, None)
        room = self.context._aps_root_waiting_room
        room.programs.discard(pid)
        index = self._root_batch_index()
        if index is not None:
            index.retire(pid)
        if self.controller.service_order is not None:
            self.controller.service_order.program_tickets.pop(pid, None)
        self.calls.pop(pid, None)

    async def abort_run(self, run, abort):
        self._initialize()
        self.aborted_runs.add(run)
        victims = [v.request_id for v in self.context.requests.values()
                   if not v.raw.pace_call.ephemeral and v.raw.pace_call.run == run and v.terminal is None]
        for rid in victims:
            await abort(rid)
        live = {v.job_id for v in self.context.requests.values()}
        for pid in list(self.calls):
            if pid.startswith(run + ":") and pid not in live:
                self._retire_program(pid)
        self.terminal_programs = {pid for pid in self.terminal_programs if not pid.startswith(run + ":")}
        return len(victims)

    def _waiting_groups(self, now, excluded):
        # The first two priority fields do not depend on the cached prefix.
        # Evaluate the remaining-prefill tie break only when admission reaches a group.
        groups = defaultdict(list)
        batches = self.controller._batch_kv_priority
        enhanced = self.controller.enhancement_active and batches is not None
        batch_programs = batches.refresh().programs if enhanced else ()
        for view in self.context.waiting:
            if view.request_id in excluded:
                continue
            rid = view.request_id
            if not self.path_state.can_enter_running(rid):
                continue
            tier = self.path_state.waiting_tier(rid, now)
            state = self.path_state.requests[rid]
            if view.job_id in batch_programs and state.resume_kind is None and not state.ever_started:
                key = (2, batches.sorting_batch(view.job_id), 0, state.arrival_time, rid)
                needs_prefix = True
            else:
                key = self.path_state.waiting_key(rid, now, remaining_uncached_prefill=0, known_tier=tier)
                needs_prefix = tier == 3
            groups[key[:2]].append((key, needs_prefix, view))
        return [groups[key] for key in sorted(groups)]

    def _waiting_priorities(self, group):
        priorities = {}
        for key, needs_prefix, view in group:
            if needs_prefix and len(group) > 1:
                remaining = self.context._pathwait_remaining_uncached_prefill(view)
                key = key[:2] + (remaining,) + key[3:]
            priorities[view.request_id] = key
        return priorities

    def _rank_waiting_group(self, group):
        priorities = self._waiting_priorities(group)
        self.context.waiting.refresh_priorities(priorities)
        return sorted((view.raw for _, _, view in group), key=lambda request: priorities[request.request_id])

    def _expire(self, output, now):
        if not (self.queue_timeout_s or self.execution_timeout_s):
            return
        for rid, view in tuple(self.context.requests.items()):
            if view.is_finished():
                continue
            if view.started_at is None:
                if not self.queue_timeout_s or now - view.arrival_time < self.queue_timeout_s:
                    continue
                reason = "queue_timeout"
            elif self.execution_timeout_s and now - view.started_at >= self.execution_timeout_s:
                reason = "execution_timeout"
            else:
                continue
            self.abort_request(rid)
            output.rejected_requests[rid] = reason
            self._increment(reason)

    def _admission_tokens(self, request, num_new):
        # Include the entire known input and replay. Do not reserve future samples.
        return max(request.num_prefill_tokens, request.num_computed_tokens + num_new)

    def _can_admit_waiting_partition(self, partition):
        if partition is None:
            return True
        limit = self.context.cache.pool.spec.max_requests_per_partition
        owners = self.kv_cache_manager._group_request_partitions
        return limit is None or sum(p == partition for p in owners.values()) < limit

    def _on_waiting_limit(self, requests, reason):
        # An unrelated blocked sibling cannot reject a specific restore probe.
        gate = self.controller
        tier = self.kv_cache_manager.tiering
        for request in requests:
            rid = request.request_id
            if rid not in self._visible or (tier is not None and rid in tier.pending):
                continue
            if gate.pending_probe_program is not None:
                if self.context.requests[rid].job_id != gate.pending_probe_program:
                    continue
                if gate._probe_request_ids and rid not in gate._probe_request_ids:
                    continue
            self.context._aps_waiting_admission_stop_reason = reason
            self._increment("admission_blocked_" + reason)
            return

    def _try_allocate_request_blocks(self, request, num_new_tokens, *, scheduled=None, partitions=None):
        if request.status is not RequestStatus.RUNNING and not self.kv_cache_manager.can_ensure_group_blocks(
                request.request_id, self._admission_tokens(request, num_new_tokens), partition=request.cache_partition):
            self._increment("full_input_blocked")
            return False
        return super()._try_allocate_request_blocks(
            request, num_new_tokens, scheduled=scheduled, partitions=partitions,
        )

    def _recompute_rejection(self, request):
        if request.seed is not None and request.temperature > 0 and self.outstanding[request.request_id]:
            return "seeded sampling needs confirmed outputs before preemption"
        return super()._recompute_rejection(request)

    def pause(self, request):
        if (super()._recompute_rejection(request) or request.scheduling_held or request.prefill_complete
                or self._step_output is None):
            self._increment("protected")
            return False
        if self.outstanding[request.request_id]:
            # Drain once without submitting a successor or stealing a user hold.
            self.draining.add(request.request_id)
            return False
        self._preempt_request(request, set(), {}, self._step_output)
        self._step_output.preempted_requests.append(request)
        self._increment("isolation_preemptions")
        return True

    def _limit_scheduled_tokens(self, request, *args, **kwargs):
        if request.request_id in self.draining:
            return 0
        return super()._limit_scheduled_tokens(request, *args, **kwargs)

    def _preempt_lowest_priority(self, exclude, scheduled_req_ids, num_scheduled_tokens, output):
        # PathWait and program selection govern admission and active isolation.
        # For physical pressure keep an acyclic, stable order across restarts:
        # a younger request may never reclaim an older request's local pages.
        protected = self.context.requests[exclude.request_id].arrival_key
        eligible = []
        for r in self.running:
            if (r is exclude or r.status is not RequestStatus.RUNNING
                    or r.cache_partition != exclude.cache_partition
                    or r.scheduling_held or r.prefill_complete or self._is_tail_held(r)
                    or super()._recompute_rejection(r) is not None):
                continue
            arrival = self.context.requests[r.request_id].arrival_key
            if arrival > protected:
                eligible.append((not self.outstanding[r.request_id], arrival, r))
        if not eligible:
            return None
        ready, _, victim = max(eligible, key=lambda item: item[:2])
        if not ready:
            # A sent step still owns the device pages and may produce a token.
            # Let it commit, then re-evaluate pressure before any release.
            self.draining.add(victim.request_id)
            self._pressure_drains.add(victim.request_id)
            self._increment("pressure_drains")
            return None
        self._increment("pressure_preemptions")
        return self._preempt_request(victim, scheduled_req_ids, num_scheduled_tokens, output)

    def _preempt_request(self, victim, scheduled_req_ids, num_scheduled_tokens, output):
        view = self.context.requests[victim.request_id]
        view.replay_target = max(view.replay_target, view.confirmed)
        self._checkpoint_history(view)
        self.context.cache.invalidate(victim.request_id)
        result = super()._preempt_request(victim, scheduled_req_ids, num_scheduled_tokens, output)
        view.num_preemptions += 1
        self.path_state.preempt(view.request_id, self.clock(), was_decode=bool(victim.output_token_ids))
        self.context.waiting.add_request(view)
        self._increment("event:preempt_recompute")
        return result

    def _checkpoint_history(self, view):
        """Publish confirmed full history pages. Keep generated suffixes private to this attempt."""
        req, cache = view.raw, self.kv_cache_manager
        if not self.config.enable_prefix_cache or not req.output_token_ids or self.outstanding[req.request_id]:
            return
        boundary = cache.group_prefix_cache_boundary(
            view.num_tokens, replay_tokens=self.config.speculative_prefix_cache_replay_tokens,
        )
        if boundary <= req.group_checkpoint_boundary or boundary > view.confirmed:
            return
        # Prompt hashes keep their original namespace. A random per-request root
        # separates generated full pages from ordinary shared prompt entries.
        if view.private_key is None:
            view.private_key = uuid.uuid4().bytes
        if boundary > req.num_prompt_tokens:
            history = list(req.prompt_token_ids) + req.output_token_ids
            private = cache.compute_group_block_hashes(history[:boundary], namespace=view.private_key)
            for name, values in private.items():
                current = req.group_block_hashes[name]
                current.extend(values[len(current):])
        req.group_checkpoint_boundary = boundary
        req.num_group_blocks_cached = cache.cache_group_blocks(
            req.request_id, req.group_block_hashes, boundary, req.num_group_blocks_cached,
            valid_from=req.group_cache_valid_from, checkpoint_boundary=boundary,
        )
        self._increment("history_checkpoints")

    def _withdraw_hidden_loads(self, visible):
        tier = self.kv_cache_manager.tiering
        if tier is None:
            return
        for rid in tuple(tier.pending):
            if rid in self.context.requests and rid not in visible:
                # Native LOAD retains its target fence until all ranks acknowledge.
                tier.cancel(rid)
                self.context.requests[rid].restore_gain = 0
                self._increment("withdrawn_loads")

    def _remember_restore_match(self, rid, boundary):
        view = self.context.requests[rid]
        view.potential = max(view.potential, boundary)

    def _use_tiering(self, request):
        tier = self.kv_cache_manager.tiering
        if tier is None:
            return False
        if not self.min_gain or request.request_id in tier.pending:
            return True
        best = self.context.cache.best_hit(request)
        return best - self.context.requests[request.request_id].restore_base >= self.min_gain

    def _restore_destinations(self, tier):
        # Reserve headroom for readers of an in-flight copy in its *own*
        # partition. These are not running slots and must not block cold work.
        if len(tier.pending) + len(self.running) >= self.config.max_num_running_reqs:
            return ()
        limit = self.context.cache.pool.spec.max_requests_per_partition
        if limit is None or not tier.pending:
            return None
        loads = Counter(p for _, p, _ in self.kv_cache_manager.iter_group_load())
        return tuple(p for p in self.context.cache.partitions if loads[p] < limit)

    def _hot_destination(self, request, hit, owner, token_budget, partition_token_budgets):
        if partition_token_budgets is None:
            return owner
        start = self._prefill_start(request, hit)
        usable = tuple(
            p for p, remaining in partition_token_budgets.items()
            if self._limit_scheduled_tokens(request, min(token_budget, remaining), computed=start, partition=p)
        )
        if owner in usable:
            return owner
        # Try another equally hot partition before spending our one deferral.
        _, other_hit, other = self.kv_cache_manager.select_group_prefix_blocks(
            request.group_block_hashes, max_cache_hit_tokens=hit, partitions=usable,
            load_tokens=request.prefix_input_tokens)
        return other if other_hit == hit else None

    def _prepare_waiting_group(self, request, token_budget, partition_token_budgets):
        rid = request.request_id
        if not self.path_state.can_enter_running(rid):
            return False, 0
        view = self.context.requests[rid]
        cache = self.kv_cache_manager
        if not self.config.enable_prefix_cache:
            return True, 0
        tier = cache.tiering
        pending = tier.pending.get(rid) if tier is not None else None
        if pending is not None and pending.remaining:
            return False, 0
        preferred = destinations = None
        resident = None
        if pending is None and request.group_checkpoint_boundary:
            potential = cache.group_history_prefix_hit(request.group_block_hashes, request.group_checkpoint_boundary)
            view.potential = max(view.potential, potential)
            if potential and not view.deferred_prefix and self.running:
                resident = self.context.cache.resident(request)
                if resident[1] >= potential:
                    preferred = self._hot_destination(
                        request, potential, resident[2], token_budget, partition_token_budgets)
                if (preferred is None and (resident[1] >= potential
                                           or self.context.cache.best_hit(request) < potential)):
                    view.deferred_prefix = True
                    self._increment("prefix_deferrals")
                    return False, 0
        if tier is not None and pending is None:
            view.restore_base = (resident or self.context.cache.resident(request))[1]
            view.restore_gain = 0
            destinations = self._restore_destinations(tier)
            if destinations == () and self.context.cache.best_hit(request) > view.restore_base:
                self._increment("restore_deferrals")
                return False, 0
        ready, best = super()._prepare_waiting_group(
            request, token_budget, partition_token_budgets,
            restore_partitions=destinations, preferred_partition=preferred)
        if tier is not None:
            if pending is None and rid in tier.pending:
                load = tier.pending[rid]
                self._increment("restore_requested_prefix_tokens", load.boundary)
                view.restore_gain = max(0, load.boundary - view.restore_base)
                self._increment("restore_requests")
            elif pending is not None and pending.failed:
                view.restore_gain = 0
                self._increment("failed_loads")
        return ready, best

    def _on_scheduled(self, scheduled):
        rid = scheduled.request.request_id
        state = self.path_state.requests[rid]
        if state.wait_started_at is None:
            return
        self.context.waiting.remove_request(self.context.requests[rid])
        self.context.cache.invalidate(rid)
        view = self.context.requests[rid]
        if not state.ever_started:
            view.started_at = self.clock()
        self._increment("event:resumed" if state.ever_started else "event:first_execution")
        self.path_state.enter_running(rid, self.clock())
        hit = scheduled.request.prefix_cache_hit_tokens
        self._increment("placement_dp_" + str(scheduled.cache_partition))
        self._increment("prefix_hit_tokens", hit)
        self._increment("prefix_skipped_tokens", min(hit, scheduled.num_computed_tokens))
        if view.potential > hit:
            self._increment("lost_prefix_tokens", view.potential - hit)
            self._increment("partial_fallbacks" if hit else "cold_fallbacks")
        view.potential = 0
        view.deferred_prefix = False
        view.restore_gain = min(view.restore_gain, max(0, hit - view.restore_base))

    def _schedule_waiting(self, output, token_budget, *, partition_token_budgets=None):
        # Postpone costly history lookups until a prefill step actually has room.
        if token_budget > 0 and len(self.running) < self.config.max_num_running_reqs:
            staged = [r for r in self.waiting if r.request_id not in self._visible]
            self.waiting = deque(r for group in self._groups for r in self._rank_waiting_group(group))
            self.waiting.extend(staged)
        return super()._schedule_waiting(output, token_budget, partition_token_budgets=partition_token_budgets)

    def _schedule(self, output, *, allow_reject_stalled):
        self._initialize()
        now = self.clock()
        self._expire(output, now)
        self._release_roots(now)
        self.context._aps_waiting_admission_stop_reason = None
        # Suppress a successor through the first turn after the last ack, so a
        # victim earlier in the running list can be reclaimed without racing it.
        self.draining = self._pressure_drains
        self._pressure_drains = {rid for rid in self.draining if self.outstanding[rid]}
        self.controller.before_schedule()
        self._step_output = output
        try:
            self.controller.preempt_isolated_running(now)
        finally:
            self._step_output = None
        excluded = {r.request_id for r in output.preempted_requests}
        excluded.update(r.request_id for r in self.waiting if self.outstanding[r.request_id])
        groups = self._waiting_groups(now, excluded)
        visible = {v.request_id for group in groups for _, _, v in group}
        self._withdraw_hidden_loads(visible)
        hidden = [r for r in self.waiting if r.request_id not in visible]
        self._groups, self._visible = groups, visible
        self.waiting = deque(r for r in self.waiting if r.request_id in visible)
        try:
            super()._schedule(output, allow_reject_stalled=allow_reject_stalled)
        finally:
            self.waiting.extend(hidden)
            self._groups = self._visible = None
        for rid in output.rejected_requests:
            self._finish(rid, "cancelled")
        self._dispatch(output)
        return output

    def _dispatch(self, output):
        tokens, before, epochs, replay, restored = {}, {}, {}, set(), 0
        key = id(output)
        for item in output.scheduled_requests:
            rid = item.request.request_id
            view = self.context.requests[rid]
            tokens[rid], before[rid] = item.num_new_tokens, item.num_computed_tokens
            epochs[rid] = view.num_preemptions
            if before[rid] < view.replay_target:
                replay.add(rid)
                self._increment("replayed_tokens", min(tokens[rid], view.replay_target - before[rid]))
            restored += view.restore_gain
            view.restore_gain = 0
            self.outstanding[rid] += 1
            self.batch_by_row[id(item)] = key
        self._increment("restored_prefix_gain_tokens", restored)
        dispatch = Dispatch(tokens, before, frozenset(replay), epochs, restored_tokens=restored)
        self.controller.after_schedule(dispatch)
        if tokens:
            self.dispatches[key] = dispatch
        else:
            self.controller.telemetry.pending.pop(id(dispatch), None)
            self.controller.speed.pending.pop(id(dispatch), None)
        self._observe_policy()

    def _observe_policy(self):
        gate = self.controller
        state = (gate.enhancement_active, gate.gamma, frozenset(gate.selected), gate.cost.active)
        if state != self.policy_state:
            self.policy_state = state
            self._increment("event:state_transition")

    def abort_request(self, request_id):
        super().abort_request(request_id)
        self._finish(request_id, "cancelled")

    def finish_request(self, request_id, status):
        super().finish_request(request_id, status)
        self._finish(request_id, "cancelled" if status is RequestStatus.FINISHED_ABORTED else "done")

    def delivery_result(self, request, success):
        # An engine-managed parent is eligible only after parsing and worker release.
        request.pace_wait_delivery = False
        view = self.context.requests.get(request.request_id) if self.context else None
        if view is not None and view.raw is request and request.status.is_finished:
            self._finish(request.request_id, "done" if success else "cancelled")

    def _finish(self, rid, kind):
        view = self.context.requests.get(rid) if self.context is not None else None
        if view is None or view.terminal is not None:
            return
        if kind == "done" and view.raw.pace_wait_delivery:
            return
        room = self.context._aps_root_waiting_room
        if room.pending.pop(rid, None) is not None:
            room.records.pop(rid, None)
        self.context.waiting.remove_request(view)
        view.terminal = kind
        self.calls[view.job_id][view.raw.pace_call.call] = kind
        if kind == "done":
            self.path_state.finish(rid, self.clock())
        if not self.outstanding[rid]:
            self._forget(view)

    def _forget(self, view):
        rid = view.request_id
        self._pressure_drains.discard(rid)
        self.draining.discard(rid)
        if rid in self.path_state.requests:
            self.controller.on_request_finishing(view)
            self.path_state.forget(rid)
            self.controller.forget(rid)
        self.context.requests.pop(rid)
        self.context.cache.invalidate(rid)
        if self.controller.service_order is not None:
            self.controller.service_order.tickets.pop(rid, None)
        call = view.raw.pace_call
        if call.ephemeral or call.run in self.aborted_runs or view.job_id in self.terminal_programs:
            if not any(v.job_id == view.job_id for v in self.context.requests.values()):
                self._retire_program(view.job_id)

    def _complete(self, key, completion):
        dispatch = self.dispatches.pop(key)
        self.projected_frontiers = completion.committed or {}
        try:
            self.controller.observe_model_step(dispatch, completion)
        finally:
            self.projected_frontiers = {}
            for rid in dispatch.scheduled_tokens:
                self.outstanding[rid] -= 1
                if not self.outstanding[rid]:
                    del self.outstanding[rid]
                    view = self.context.requests[rid]
                    if view.terminal is not None:
                        self._forget(view)
        self._observe_policy()

    def discard_scheduled_request(self, scheduled):
        super().discard_scheduled_request(scheduled)
        key = self.batch_by_row.pop(id(scheduled), None)
        if key is not None and key not in self.batch_by_row.values():
            self._complete(key, Completion(valid=False, committed={}))

    def update_from_output(self, scheduler_output, new_token_ids):
        key = id(scheduler_output)
        dispatch = self.dispatches.get(key)
        rows = super().update_from_output(scheduler_output, new_token_ids)
        if dispatch is None:
            return rows
        committed = {}
        for item in scheduler_output.scheduled_requests:
            self.batch_by_row.pop(id(item), None)
            rid = item.request.request_id
            view = self.context.requests[rid]
            if view.num_preemptions == dispatch.epochs[rid] and view.terminal is None:
                committed[rid] = dispatch.computed_before[rid] + dispatch.scheduled_tokens[rid]
                view.confirmed = committed[rid]
        feedback = Completion.from_outputs(rows)
        for rid in feedback.finished:
            self._finish(rid, "done")
        self._complete(key, Completion(feedback.accepted_tokens, feedback.finished,
                                       valid=bool(committed), committed=committed))
        return rows

    def diagnostics(self):
        self._initialize()
        details = self.controller.snapshot()
        tier = self.kv_cache_manager.tiering
        cost = details["restore_cost_policy"]
        cost["restore_measurement"] = "Incremental logical DDR coverage at dispatch"
        cost["unresolved_async_loads"] = len(tier.loads) if tier is not None else 0
        return {"identity": self.identity, "controller": details, "metrics": self.metrics()}

    def metrics(self):
        if self.controller is None:
            return {"ready": False}
        gate = self.controller
        cache = self.context.cache
        free = [{name: cache.manager.group_num_free_blocks(name, p) for name in cache.manager.group_names}
                for p in cache.partitions]
        per_partition = cache.pool.blocks_per_partition
        peak = max((1.0 - row["c1a"] / per_partition for row in free), default=0.0) if per_partition else 0.0
        return dict(ready=True, policy=gate.POLICY, variant=self.identity["variant"],
                    configuration_sha256=self.identity["configuration_sha256"],
                    runtime_sha256=self.identity["runtime_sha256"],
                    selected=len(gate.selected), programs=len(self.calls), running=len(self.running),
                    waiting=len(self.waiting), root_pending=len(self.context._aps_root_waiting_room.pending),
                    enhancement_active=gate.enhancement_active, gamma=gate.gamma,
                    cost_active=gate.cost.active, speed_active=gate.speed.active, kv_active=gate.kv_util.active,
                    capacity_c1a=cache.capacity_blocks, free_c1a=cache.free_blocks,
                    free_by_partition=free, max_partition_usage=peak,
                    admission_c1a=cache.gate_capacity_blocks, max_queued=self.max_queued,
                    ddr=dict(cache.manager.tiering.tier.counters) if cache.manager.tiering is not None else {},
                    counters=dict(self.counters))
