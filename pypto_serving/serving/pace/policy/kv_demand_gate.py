# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""P3: request KV demand controls Program visibility.

Supported backend: one uniform full-attention KV group, no speculative decode.
The opt-in preemption arm also suspends isolated running requests through the
native scheduler preemption path. No future output or worker RPC is introduced.
"""
from collections import Counter, defaultdict
from itertools import chain
import heapq
import math
import time

from .indexed_gate import IndexedRatioGate
from .selection_trace import SelectionTraceMixin
from .waiting_ratio_observation import RoundTrace
from .batch_kv_priority import RootBatchKVPriority
from .batch_kv_restore import BatchKVRestore


class DemandSnapshot:
    def __init__(self, by_program, missing_by_program=None, loaded_programs=None, program_sigs=None):
        self.by_program = by_program
        self.program_sigs = program_sigs
        # Original missing keys are (request_id, offset), so they never share
        # across requests or Programs. Their union size is exactly their sum.
        self.missing_by_program = dict(missing_by_program or {})
        # A scanned Program can have zero demand between tool calls.
        self.loaded_programs = (by_program.keys() | self.missing_by_program.keys()
                                if loaded_programs is None else set(loaded_programs))

    def has_loaded(self, program):
        return program in self.loaded_programs

    def covers(self, programs):
        return self.loaded_programs.issuperset(programs)

    def has_program(self, program):
        return bool(self.by_program.get(program) or
                    self.missing_by_program.get(program, 0))

    def include(self, other):
        if not self.loaded_programs:
            self.program_sigs = {} if other.program_sigs is not None else None
        if other.program_sigs is None:
            self.program_sigs = None
        elif self.program_sigs is not None:
            self.program_sigs.update(other.program_sigs)
        self.loaded_programs.update(other.loaded_programs)
        if other.program_sigs is not None:
            # Versioned scans always emit both maps for every live Program.
            self.by_program.update(other.by_program)
            self.missing_by_program.update(other.missing_by_program)
            return
        for program in other.by_program.keys() | other.missing_by_program.keys():
            self.by_program[program] = other.by_program.get(program, set())
            self.missing_by_program[program] = other.missing_by_program.get(program, 0)

    def union_keys(self, programs):
        return frozenset().union(*(self.by_program.get(p, ()) for p in programs))

    def blocks(self, programs):
        result = set()
        missing = 0
        for program in programs:
            result.update(self.by_program.get(program, ()))
            missing += self.missing_by_program.get(program, 0)
        return len(result) + missing

    def newest_victim(self, programs, arrival, order, waits=None):
        owners = Counter(key for p in programs for key in self.by_program.get(p, ()))
        candidates = [p for p in programs if self.has_program(p)]
        if not candidates:
            return None, 0
        # Original Program arrival remains fixed across subsequent requests and
        # restore probes. Registration order only breaks equal-arrival ties.
        # A zero-gain shared owner can still be removed to unlock the group.
        victim = max(candidates, key=lambda p: (
            ((waits[p][0],) if waits is not None else ())
            + (arrival[p], order[p], p)))
        gain = self.missing_by_program.get(victim, 0) + sum(
            owners[key] == 1 for key in self.by_program.get(victim, ()))
        return victim, gain


class KVDemandGate(SelectionTraceMixin, IndexedRatioGate):
    POLICY = 'r1-v3-kv-demand-p3'

    def __init__(self, scheduler, emit, config, *, clock=None, gamma=None,
                 preempt_on_isolation=None, hysteresis_low=None, victim_order=None):
        self.diagnostics_enabled = scheduler.pace_config.diagnostics
        self.preempt_on_isolation = (True
                                     if preempt_on_isolation is None else preempt_on_isolation)
        self.liveness_floor = scheduler.pace_config.liveness_floor
        self._isolation_preemptions = []
        self._isolation_victims = []
        self.victim_order = (scheduler.pace_config.restore_cost.victim_order
                              if victim_order is None else victim_order)
        if self.victim_order not in {'newest_arrival', 'longest_wait'}:
            raise ValueError(f'unknown KV-demand victim order: {self.victim_order!r}')
        if config.mode != 'ratio_isolate_forced':
            raise ValueError('KV-demand control requires the indexed ratio gate')
        self.gamma = float(gamma if gamma is not None else scheduler.pace_config.restore_cost.gamma_high)
        if not math.isfinite(self.gamma) or not self.gamma > 0:
            raise ValueError('gamma must be finite and positive')
        low = scheduler.pace_config.restore_cost.gamma_low if hysteresis_low is None else hysteresis_low
        self.hysteresis_low = None if low is None else float(low)
        if self.hysteresis_low is not None and (
                not math.isfinite(self.hysteresis_low)
                or not 0 < self.hysteresis_low < self.gamma):
            raise ValueError('hysteresis low must be finite and in (0, gamma)')
        self.block_size = int(scheduler.cache.block_size)
        self.capacity_blocks = int(scheduler.cache.gate_capacity_blocks)
        if self.capacity_blocks <= 0:
            raise ValueError('no usable KV blocks')
        self._live_requests = {str(r.request_id): r for r in scheduler.requests.values()
                               if not self._request_finished(r)}
        self._program_demand_cache = {}
        self._selected_union_cache = None
        self._restore_choice_cache = None
        self._probe_request_ids = set()
        self._waiting_ratio_observer = RoundTrace(enabled=scheduler.pace_config.diagnostics, running_kv=scheduler.pace_config.running_kv_observe)
        self._last_ratio_decision = {}
        self._demand_stats = Counter()
        self._last_demand = {}
        self._last_snapshot = DemandSnapshot({})
        self._demand_rounds = []
        self._batch_kv_priority = (RootBatchKVPriority(scheduler)
                                  if scheduler.pace_config.batch_priority else None)
        self._batch_kv_restore = (BatchKVRestore(scheduler, self._batch_kv_priority)
            if scheduler.pace_config.batch_restore else None)
        super().__init__(scheduler, emit, config, clock=clock)

    @staticmethod
    def _request_finished(request):
        return request.is_finished()

    def _protected(self, request):
        if not self.preempt_on_isolation:
            return super()._protected(request)
        # A PREEMPTED/WAITING local replay, including existing outputs,
        # must stay hidden until its Program is selected again.
        status = getattr(request, 'status', None)
        return getattr(status, 'name', None) in {
            'RUNNING'}

    def preempt_isolated_running(self, timestamp):
        """Called inside native schedule before any current-step allocation.

        Return the suspended policy views after PyPTO releases their device KV.
        Identity and accepted output remain live; the next native dispatch
        rebuilds missing state before generation resumes.
        """
        if not self.preempt_on_isolation:
            return []
        preempted = []
        for request in list(self.scheduler.running):
            if self.program(request) in self.selected:
                continue
            if self.scheduler.pause(request, timestamp) is False:
                continue
            preempted.append(request)
            if self.diagnostics_enabled:
                self._isolation_preemptions.append((timestamp, str(request.request_id),
                                                    self.program(request)))
        if self.diagnostics_enabled:
            self._demand_stats['isolation_request_preemptions'] += len(preempted)
        return preempted

    def _denominator(self):
        return len(self._live_requests)

    def _singleton_demand_exception(self, demand, selected, program=None):
        return False

    def on_arrival(self, request):
        if not self._request_finished(request):
            self._live_requests[str(request.request_id)] = request
        return super().on_arrival(request)

    def on_request_finishing(self, request):
        self._live_requests.pop(str(request.request_id), None)

    def forget(self, request_id):
        self._live_requests.pop(str(request_id), None)
        result = super().forget(request_id)
        self._reset_if_drained()
        return result

    def _reset_if_drained(self):
        if not self._live_requests and not self.program_order:
            self._program_demand_cache.clear()
            self._selected_union_cache = self._restore_choice_cache = None
            self.pending_probe_program = None
            self._probe_request_ids.clear()
            self.accept_new = True

    def on_lifecycle(self, event):
        result = super().on_lifecycle(event)
        if result['terminal']:
            self._program_demand_cache.pop(str(event['program_id']), None)
            self._selected_union_cache = self._restore_choice_cache = None
        if self.pending_probe_program is None:
            self._probe_request_ids.clear()
        self._reset_if_drained()
        return result

    def _cached_demand(self, requested_programs, cache):
        # Same-page decode changes token counts but not the page demand.
        # No snapshot, request or mutable block list is retained across steps.
        groups = defaultdict(list)
        cow = getattr(cache, 'copy_on_write_demand', None)
        for rid, request in self._live_requests.items():
            program = self.program(request)
            if requested_programs is not None and program not in requested_programs:
                continue
            if request.is_finished():
                continue
            tokens = int(request.num_tokens)
            required = (tokens + self.block_size - 1) // self.block_size
            assigned = cache.assigned_block_version(rid)
            prefix = None
            if assigned is None and cache.enable_caching:
                prefix = cache.lookup_prefix_version(request.block_hashes, max(0, tokens - 1))
            groups[program].append((rid, required, assigned, prefix,
                                    cow(request, tokens) if cow is not None else 0))

        programs, missing, sigs = {}, {}, {}
        for program, rows in groups.items():
            sig = tuple(rows)
            cached = self._program_demand_cache.get(program)
            if cached is None or cached[0] != sig:
                pages = set()
                private = 0
                for rid, required, _, _, extra in rows:
                    blocks = cache.assigned_block_ids(rid)
                    if not blocks and cache.enable_caching:
                        request = self._live_requests[rid]
                        blocks = cache.lookup_prefix_block_ids(
                            request.block_hashes, max(0, int(request.num_tokens) - 1))
                    pages.update(blocks[:required] if len(blocks) > required else blocks)
                    private += max(0, required - len(blocks)) + extra
                cached = sig, frozenset(pages), private
                self._program_demand_cache[program] = cached
            sigs[program], programs[program], missing[program] = cached
        return DemandSnapshot(programs, missing, requested_programs, sigs)

    def _selected_demand(self, demand):
        if demand.program_sigs is None:
            return None, None, demand.blocks(self.selected)
        key = tuple((p, demand.program_sigs.get(p)) for p in sorted(self.selected))
        cached = self._selected_union_cache
        if cached is not None and cached[0] == key:
            return cached[:3]
        owners = {p: demand.by_program.get(p, frozenset()) for p in self.selected}
        # Prefill normally extends just one table. Reuse the union only when
        # every old contribution survives, including any shared prefix pages.
        if cached is not None and owners.keys() == cached[3].keys():
            changed = [(old, owners[p]) for p, old in cached[3].items() if old is not owners[p]]
            if all(old <= new for old, new in changed):
                pages = cached[1].union(*(new for _, new in changed))
            else:
                pages = demand.union_keys(self.selected)
        else:
            pages = demand.union_keys(self.selected)
        before = len(pages) + sum(demand.missing_by_program.get(p, 0) for p in self.selected)
        self._selected_union_cache = key, pages, before, owners
        return key, pages, before

    def _read_demand(self, requested_programs=None, *, include_pending_roots=False):
        begin = time.perf_counter_ns() if self.diagnostics_enabled else 0
        cache = self.scheduler.cache
        timer = getattr(getattr(self.scheduler, "owner", None), "schedule_timer", None)
        if (not self.diagnostics_enabled
                and not include_pending_roots and timer is None
                and getattr(cache, 'assigned_block_version', None) is not None
                and getattr(cache, 'lookup_prefix_version', None) is not None
                and getattr(cache, 'assigned_block_ids', None) is not None
                and getattr(cache, 'lookup_prefix_block_ids', None) is not None):
            return self._cached_demand(requested_programs, cache)
        programs = defaultdict(set)
        missing = Counter()
        copy_on_write = getattr(cache, 'copy_on_write_demand', None)
        assigned_ids = getattr(cache, 'assigned_block_ids', None)
        prefix_ids = getattr(cache, 'lookup_prefix_block_ids', None)
        requests = checks = lookups = 0
        live = self._live_requests.items()
        room = getattr(self.scheduler, '_aps_root_waiting_room', None) if include_pending_roots else None
        pending = room.pending if room is not None else ()
        if pending:
            # Ingress and scheduler registration run on the same engine thread.
            live = chain(live, ((rid, entry[0]) for rid, entry in pending.items()
                                if rid not in self._live_requests))
        for rid, request in live:
            if self._request_finished(request):
                continue
            if self.diagnostics_enabled:
                checks += 1
            program = self.program(request)
            if requested_programs is not None and program not in requested_programs:
                continue
            if self.diagnostics_enabled:
                requests += 1
            # num_tokens includes the complete prompt and output produced so far.
            # No max_tokens, sampling length, future tools or frozen outputs.
            tokens = int(request.num_tokens)
            required = (tokens + self.block_size - 1) // self.block_size
            # An unreleased root has a prompt and may share cached prefixes,
            # but does not own a native block table yet.
            raw_ids = assigned_ids is not None
            if pending and rid not in self._live_requests:
                blocks = ()
            else:
                blocks = assigned_ids(rid) if raw_ids else cache.assigned_blocks(rid)
            if not blocks and cache.enable_caching:
                # Read-only prefix lookup, without changing stats, refs or LRU.
                raw_ids = prefix_ids is not None
                lookup = prefix_ids if raw_ids else cache.lookup_prefix
                blocks = lookup(request.block_hashes, max(0, tokens - 1))
                if self.diagnostics_enabled:
                    lookups += 1
            resident = blocks[:required] if len(blocks) > required else blocks
            if timer is not None:
                timer.candidates(page_references=len(resident))
            programs[program].update(resident if raw_ids else (int(b.block_id) for b in resident))
            # Missing KV is request-private until the backend actually shares it.
            missing[program] += max(0, required - len(resident))
            if copy_on_write is not None:
                missing[program] += copy_on_write(request, tokens)
        if self.diagnostics_enabled:
            self._demand_stats['request_scans'] += requests
            self._demand_stats['live_request_filter_checks'] += checks
            self._demand_stats['prefix_lookups'] += lookups
            self._demand_stats['kv_read_wall_ns'] += time.perf_counter_ns() - begin
        return DemandSnapshot(dict(programs), missing, requested_programs)

    def _demand_for(self, programs, demand=None):
        if demand is None:
            demand = getattr(self, '_step_demand', None)
        if demand is None:
            return self._read_demand(programs)
        if not demand.covers(programs):
            demand.include(self._read_demand(programs - demand.loaded_programs))
        return demand

    def _cumulative_wait_scores(self, programs, now):
        # Native cumulative path queue time, including inherited parent wait.
        # RUNNING wait stays frozen; tool-only Programs have no live request.
        scores = {}
        state = self.scheduler._pathwait_state
        for rid, request in self._live_requests.items():
            program = self.program(request)
            if program not in programs or self._request_finished(request):
                continue
            value = (float(state.requests[rid].cumulative_path_wait_s(now)), rid)
            scores[program] = max(scores.get(program, value), value)
        return scores

    def _oldest_restore_candidate(self):
        while self._probe_heap:
            order, program = self._probe_heap[0]
            if program in self._isolated_pressure and self.program_order.get(program) == order:
                return program
            heapq.heappop(self._probe_heap)
        return None

    def _cancel_probe(self, reason):
        program = self.pending_probe_program
        self.pending_probe_program = None
        self._probe_request_ids.clear()
        if program is not None:
            self._set_selected(self.selected - {program}, reason)

    def _ratio_decision(self, now):
        begin = time.perf_counter_ns() if self.diagnostics_enabled else 0
        self._reset_if_drained()
        self._waiting_ratio_observer.before(self, now)
        if self.diagnostics_enabled:
            before_forced, before_waiting, _, _ = self._forced_counts(self._visible_pressure_waiting(), now)
        # Only selected Programs can be victims. An isolated Program matters
        # here only if it becomes the current FIFO restoration candidate.
        # Native lookups are still fresh on every relevant decision.
        demand = self._demand_for(self.selected)
        selected_sig, selected_keys, before = self._selected_demand(demand)
        selected = set(self.selected)
        limit = self.gamma * self.capacity_blocks
        hysteresis = self.hysteresis_low is not None
        triggered = before >= limit if hysteresis else before > limit
        target = self.hysteresis_low * self.capacity_blocks if hysteresis else limit
        action = 'hold'
        candidate = None
        removed = []
        order = getattr(self, 'service_order', None)
        if triggered and order is not None:
            order.prepare_isolation(now)
        waits = (self._cumulative_wait_scores(selected, now)
                 if self.victim_order == 'longest_wait' and triggered else None)
        # A complete isolation burst happens before native allocation. Once it
        # reaches the low target, later rounds wait for the high trigger again.
        while triggered and (demand.blocks(selected) >= target if hysteresis
                             else demand.blocks(selected) > target):
            if ((self.liveness_floor and sum(demand.has_program(p) for p in selected) <= 1)
                    or self._singleton_demand_exception(demand, selected)):
                if self.diagnostics_enabled:
                    self._demand_stats['liveness_floor_retained_last_program'] += 1
                break
            batch_choice = (self._batch_kv_priority.choose(demand, selected, self.program_order, now)
                            if self._batch_kv_priority is not None else None)
            if batch_choice is None:
                victim, gain = demand.newest_victim(
                    selected, self.program_order if order is not None else self.scheduler._pathwait_state.program_arrival,
                    self.program_order, waits=waits)
            else:
                victim, gain = batch_choice
            if victim is None:
                raise RuntimeError('positive demand without an isolation candidate')
            if waits is not None and self.diagnostics_enabled:
                wait_s, rid = waits[victim]
                self._isolation_victims.append((now, victim, rid, wait_s, gain,
                    sum(demand.has_program(p) for p in selected)))
            selected.remove(victim)
            removed.append((victim, gain))
        if removed:
            if self.pending_probe_program not in selected:
                self.pending_probe_program = None
                self._probe_request_ids.clear()
            self._set_selected(selected, 'p3_kv_demand_drop')
            if self.diagnostics_enabled:
                self._demand_stats['isolated_program_entries'] += len(removed)
                self._demand_stats['isolation_episodes'] += 1
            action = 'isolate'
        elif self.pending_probe_program is not None:
            # The trial cannot be confirmed by an already-protected request.
            still_live = self._probe_request_ids & self._live_requests.keys()
            if not still_live:
                self._cancel_probe('p3_restore_requests_finished')
                action = 'probe_cancelled'
            else:
                action = 'probe_pending'
        else:
            candidate = self._oldest_restore_candidate()
            if candidate is not None:
                marginal = None
                if self._batch_kv_restore is not None:
                    candidate = self._batch_kv_restore.choose(
                        self, demand, candidate, now, selected_keys=selected_keys, selected_sig=selected_sig)
                    marginal = self._batch_kv_restore.last_marginal
                if not demand.has_loaded(candidate):
                    demand.include(self._read_demand({candidate}))
                post_add = (before + marginal if marginal is not None
                            else demand.blocks(self.selected | {candidate}))
                # Preserve the low-to-high headroom after a restore probe;
                # single-threshold runs retain their existing admission rule.
                fits = post_add < target if hysteresis else post_add <= limit
                floor_restore = (self.liveness_floor and before == 0
                    and not any(self._protected(r) for r in self._live_requests.values()))
                risk_guard = getattr(self, '_v3_restore_allowed', None)
                if floor_restore and risk_guard is not None:
                    floor_restore = risk_guard(candidate, record=False)
                if fits or floor_restore or self._singleton_demand_exception(demand, self.selected, candidate):
                    if floor_restore and not fits:
                        if self.diagnostics_enabled:
                            self._demand_stats['liveness_floor_restore_probes'] += 1
                    self._probe_request_ids = {
                        rid for rid, request in self._by_program.get(candidate, {}).items()
                        if self._cached_pressure.get(rid, False)
                    }
                    restored = (self._start_restore_probe('p3_kv_demand_restore', candidate=candidate)
                        if self._batch_kv_restore is not None else
                        self._start_restore_probe('p3_kv_demand_restore'))
                    assert restored == candidate and self._probe_request_ids
                    if self.diagnostics_enabled:
                        self._demand_stats['restore_probes'] += 1
                    action = 'restore_probe'
                else:
                    if self.diagnostics_enabled:
                        self._demand_stats['restore_veto_gamma'] += 1
                    action = 'restore_veto_gamma'
        self.accept_new = (self.pending_probe_program is None
                           and not bool(self.program_order.keys() - self.selected))
        if self.diagnostics_enabled:
            after = demand.blocks(self.selected)
            after_forced, after_waiting, _, _ = self._forced_counts(self._visible_pressure_waiting(), now)
            self._last_snapshot = demand
            self._last_demand = {
                'time_s': now, 'action': action, 'blocks_before': before,
                'blocks_after': after, 'capacity_blocks': self.capacity_blocks,
                'pressure_before': before / self.capacity_blocks,
                'pressure_after': after / self.capacity_blocks,
                'isolation_triggered': triggered,
                'isolation_trigger_blocks': limit,
                'isolation_target_blocks': target,
                'restore_candidate': candidate,
                'selected_count': len(self.selected), 'removed': removed,
                'liveness_floor_enabled': self.liveness_floor,
                'protected_outside_selected_count': sum(
                    self.program(r) not in self.selected and self._protected(r)
                    for r in self._live_requests.values()),
            }
            # Same compact waiting trace schema as the previous diagnostic arms;
            # forced counts are observations only, not the P3 control signal.
            self._last_ratio_decision = {
                'time_s': now, 'visible_forced_before': before_forced,
                'visible_waiting_before': before_waiting, 'denominator': self._denominator(),
                'visible_forced_after': after_forced, 'visible_waiting_after': after_waiting,
                'action': action,
            }
            self._waiting_ratio_observer.after(self)
            self._demand_rounds.append((now, before, after, len(self.selected),
                                        self._last_demand['protected_outside_selected_count'], action))
            self._demand_stats['decisions'] += 1
            self._demand_stats['decision_wall_ns'] += time.perf_counter_ns() - begin
            self.last_pressure = self._last_demand

    def after_schedule(self, output):
        probe = self.pending_probe_program
        probe_ids = set(self._probe_request_ids)
        # Let the base latch protection/native-full state but suppress its old
        # Program-level success test, which would match old running siblings.
        self.pending_probe_program = None
        result = super().after_schedule(output)
        if probe is not None:
            dispatched = {str(rid) for rid, tokens in output.scheduled_tokens.items()
                          if int(tokens) > 0}
            if dispatched & probe_ids:
                self._probe_request_ids.clear()
                if self.diagnostics_enabled:
                    self._demand_stats['restore_probes_scheduled'] += 1
            elif self._last_native_full:
                self._set_selected(self.selected - {probe}, 'p3_restore_rejected_native')
                self._probe_request_ids.clear()
                if self.diagnostics_enabled:
                    self._demand_stats['restore_probes_rejected_native'] += 1
            else:
                self.pending_probe_program = probe
        self.accept_new = (self.pending_probe_program is None
                           and not bool(self.program_order.keys() - self.selected))
        return result

    def snapshot(self):
        result = super().snapshot()
        result['kv_demand_policy'] = {
            'policy': self.POLICY, 'gamma': self.gamma,
            'hysteresis_low': self.hysteresis_low,
            'victim_order': ('longest_cumulative_program_path_wait'
                             if self.victim_order == 'longest_wait' else 'newest_program_arrival'),
            'preempt_running_on_isolation': self.preempt_on_isolation,
            'root_deadline_s': self.scheduler.pace_config.root_deadline_s,
            'capacity_blocks': self.capacity_blocks, 'block_size': self.block_size,
            'live_request_count': len(self._live_requests),
            'counters': dict(self._demand_stats), 'last_decision': self._last_demand,
            'restore_order': (self._batch_kv_restore.POLICY if self._batch_kv_restore is not None
                              else 'program_first_registration'),
            'probe_request_ids': sorted(self._probe_request_ids),
            'trace_rounds': len(self._demand_rounds),
        }
        if self._batch_kv_priority is not None:
            result['kv_demand_policy']['victim_order'] = self._batch_kv_priority.POLICY
            result['batch_kv_isolation_policy'] = self._batch_kv_priority.snapshot()
        if self._batch_kv_restore is not None:
            result['batch_kv_restore_policy'] = self._batch_kv_restore.snapshot()
        return result

    def demand_trace_export(self):
        result = {'schema': 'aps-kv-demand-rounds-v1', 'enabled': self.diagnostics_enabled, 'gamma': self.gamma,
                'hysteresis_low': self.hysteresis_low,
                'capacity_blocks': self.capacity_blocks, 'block_size': self.block_size,
                'fields': ['monotonic_s', 'before_blocks', 'after_blocks',
                           'selected_count', 'protected_outside_selected_count', 'action'],
                'rounds': self._demand_rounds,
                'isolation_preemptions': self.isolation_preemption_export(),
                'isolation_victims': {
                    'fields': ['monotonic_s', 'program_id', 'request_id',
                               'cumulative_path_wait_s', 'marginal_blocks', 'candidate_count'],
                    'events': self._isolation_victims}}
        if self._batch_kv_priority is not None:
            result['batch_kv_isolation_victims'] = self._batch_kv_priority.export()
        if self._batch_kv_restore is not None:
            result['batch_kv_restore_candidates'] = self._batch_kv_restore.export()
        return result

    def isolation_preemption_export(self):
        return {'schema': 'aps-isolation-preemptions-v1',
                'fields': ['monotonic_s', 'request_id', 'program_id'],
                'events': self._isolation_preemptions}
