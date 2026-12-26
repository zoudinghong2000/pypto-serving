# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""Indexed control plane with corrected R1 initial Program visibility.

Indexes are scheduler-thread-owned. Workers never mutate scheduler Requests;
queue mutations refresh one request and model-pass boundaries relatch protection.
Native queue keys/order, membership, causal state and RUNNING ownership stay intact.
"""
from __future__ import annotations
from collections import defaultdict, deque
import heapq
from .pathwait_a24_gate import PathWaitA24ProgramGate
from .waiting_pool_gate import WaitingPoolGate, _GateQueueView

class _IndexedView(_GateQueueView):

    def _invalidate_order(self):
        self._ordered_visible = None

    def _visible_order(self):
        cached = getattr(self, '_ordered_visible', None)
        if cached is None:
            (owner, name) = (self._gate_owner, self._queue_name)
            members = owner._visible_members[name]
            keys = self._gate_inner._keys
            ordinals = owner._queue_ordinals[name]
            ids = sorted(members, key=lambda rid: (keys[rid], ordinals[rid]))
            cached = self._ordered_visible = deque((members[rid] for rid in ids))
        return cached

    def __iter__(self):
        yield from tuple(self._visible_order())

    def _visible_removed(self, rid):
        cached = getattr(self, '_ordered_visible', None)
        if cached is not None:
            if cached and str(cached[0].request_id) == rid:
                cached.popleft()
            else:
                self._invalidate_order()


    def refresh_priorities(self, priorities):
        visible = self._gate_owner._visible_members[self._queue_name]
        old_keys = self._gate_inner._keys
        changed = any((rid in visible and old_keys.get(rid) != key for (rid, key) in priorities.items()))
        self._gate_inner.refresh_priorities(priorities)
        if changed:
            self._invalidate_order()

    def _gate_storage_iter(self):
        return iter(self._gate_owner._queue_members[self._queue_name].values())

    def __len__(self):
        return self._gate_owner._visible_counts[self._queue_name]

    def __bool__(self):
        return len(self) != 0

    def add_request(self, request):
        self._gate_owner._validate_queue_identity(request)
        self._gate_inner.add_request(request)
        self._gate_owner._queue_added(self._queue_name, request)


    def remove_request(self, request):
        self._gate_inner.remove_request(request)
        self._gate_owner._queue_removed(self._queue_name, request)


class _PassIsolation:
    """Same pre-pass isolation check, without enumerating every hidden ID.

    The scheduler thread cannot accept arrivals inside schedule(). Queue
    removals/protection changes record the pre-change value before mutation;
    remaining members can be tested directly against the frozen selection.
    """

    def __init__(self, gate):
        self.gate = gate
        self.selected = frozenset(gate.selected)
        self.has_isolated = bool(gate._isolated_pressure)
        self.observed = {}

    def remember(self, rid, pressure, program):
        self.observed.setdefault(rid, pressure and program not in self.selected)

    def __contains__(self, rid):
        rid = str(rid)
        if rid in self.observed:
            return self.observed[rid]
        request = self.gate._registry.get(rid)
        return request is not None and self.gate._cached_pressure[rid] and (self.gate.program(request) not in self.selected)

    def intersection(self, ids):
        return {rid for rid in ids if rid in self}

    def __rand__(self, ids):
        return self.intersection(ids)

class IndexedRatioGate(PathWaitA24ProgramGate):
    """Reference gate semantics with incremental arrival bookkeeping."""

    def __init__(self, scheduler, emit, config, *, clock=None):
        self._index_ready = False
        (self._registry, self._locations) = ({}, defaultdict(set))
        (self._queue_members, self._visible_counts) = ({}, defaultdict(int))
        (self._visible_members, self._queue_ordinals) = ({}, {})
        self._queue_next_ordinal = defaultdict(int)
        self._pressure_members = {}
        (self._by_program, self._pressure_counts) = (defaultdict(dict), defaultdict(int))
        (self._cached_visible, self._cached_pressure) = ({}, {})
        (self._isolated_pressure, self._probe_heap) = (set(), [])
        self._pending_remembered = set()
        self.arrival_request_touches = 0
        super().__init__(scheduler, emit, config, clock=clock)
        for (name, old_view) in list(self.views.items()):
            inner = old_view._gate_inner
            self._queue_members[name] = {}
            self._visible_members[name] = {}
            self._queue_ordinals[name] = {}
            view = _IndexedView(inner, self)
            view._queue_name = name
            self.views[name] = view
            setattr(scheduler, name, view)
        self._index_ready = True
        for (name, view) in self.views.items():
            for request in list(view._gate_inner._requests.values()):
                self._queue_added(name, request)

    def _update_isolated_pressure(self, program):
        was_isolated = program in self._isolated_pressure
        isolated = self._pressure_counts.get(program, 0) > 0 and program not in self.selected
        if isolated:
            self._isolated_pressure.add(program)
            if not was_isolated and (program in self.program_order):
                heapq.heappush(self._probe_heap, (self.program_order[program], program))
        else:
            self._isolated_pressure.discard(program)

    def _remember_program(self, program):
        is_new = program not in self.program_order
        super()._remember_program(program)
        if is_new:
            self._pending_remembered.add(program)
            if program in self._isolated_pressure:
                heapq.heappush(self._probe_heap, (self.program_order[program], program))

    def _refresh_request(self, request):
        (rid, program) = (str(request.request_id), self.program(request))
        pressure = not self._protected(request)
        visible = not pressure or program in self.selected
        before_pressure = self._cached_pressure.get(rid, False)
        before_visible = self._cached_visible.get(rid, False)
        if rid in self._cached_pressure and pressure == before_pressure and (visible == before_visible):
            return visible
        self._pressure_counts[program] += int(pressure) - int(before_pressure)
        self._cached_pressure[rid] = pressure
        if pressure:
            self._pressure_members[rid] = request
        else:
            self._pressure_members.pop(rid, None)
        self._cached_visible[rid] = visible
        for name in self._locations[rid]:
            self._visible_counts[name] += int(visible) - int(before_visible)
            if visible:
                self._visible_members[name][rid] = request
            else:
                self._visible_members[name].pop(rid, None)
            if visible != before_visible:
                self.views[name]._invalidate_order()
        self._update_isolated_pressure(program)
        return visible

    def _validate_queue_identity(self, request):
        existing = self._registry.get(str(request.request_id))
        if existing is not None and existing is not request:
            raise ValueError('Policy request identity cannot replace a live request')

    def _queue_added(self, name, request):
        (rid, program) = (str(request.request_id), self.program(request))
        existing = self._registry.get(rid)
        self._validate_queue_identity(request)
        if name in self._locations[rid]:
            if self._cached_visible[rid]:
                self.views[name]._invalidate_order()
            self._refresh_request(request)
            return
        if existing is not None:
            self._visible_counts[name] += int(self._cached_visible[rid])
            if self._cached_visible[rid]:
                self._visible_members[name][rid] = request
                self.views[name]._invalidate_order()
        self._locations[rid].add(name)
        self._registry[rid] = request
        self._queue_members[name][rid] = request
        self._by_program[program][rid] = request
        self._queue_ordinals[name][rid] = self._queue_next_ordinal[name]
        self._queue_next_ordinal[name] += 1
        self._refresh_request(request)

    def _queue_removed(self, name, request):
        (rid, program) = (str(request.request_id), self.program(request))
        if name not in self._locations.get(rid, ()):
            return
        was_visible = self._cached_visible[rid]
        self._visible_counts[name] -= int(was_visible)
        self._queue_members[name].pop(rid)
        self._visible_members[name].pop(rid, None)
        self._queue_ordinals[name].pop(rid)
        if was_visible:
            self.views[name]._visible_removed(rid)
        self._locations[rid].remove(name)
        if not self._locations[rid]:
            self._locations.pop(rid)
            self._registry.pop(rid)
            self._by_program[program].pop(rid)
            if not self._by_program[program]:
                self._by_program.pop(program)
            self._pressure_counts[program] -= int(self._cached_pressure.pop(rid))
            self._cached_visible.pop(rid)
            self._pressure_members.pop(rid, None)
            self._update_isolated_pressure(program)

    def eligible(self, request):
        if self._index_ready and str(request.request_id) in self._registry:
            return self._refresh_request(request)
        return super().eligible(request)

    def _all_waiting(self):
        if not self._index_ready:
            return super()._all_waiting()
        return list(self._registry.values())

    def _pressure_waiting(self):
        if not self._index_ready:
            return super()._pressure_waiting()
        return list(self._pressure_members.values())

    def _visible_pressure_waiting(self):
        if not self._index_ready:
            return super()._visible_pressure_waiting()
        return [request for program in self.selected for (rid, request) in self._by_program.get(program, {}).items() if self._cached_pressure[rid]]

    def _has_visible_pressure_waiting(self):
        if not self._index_ready:
            return super()._has_visible_pressure_waiting()
        return any((self._pressure_counts.get(program, 0) > 0 for program in self.selected))


    def _latch_dispatched(self, dispatched):
        super()._latch_dispatched(dispatched)
        if self._index_ready:
            for rid in dispatched:
                request = self._registry.get(rid)
                if request is not None:
                    self._refresh_request(request)

    def _ratio_decision(self, now):
        # This is the active formal ratio controller with diagnostic snapshots
        # removed.  The pool counts, selected set, restore-probe state and
        # admission decision are byte-for-byte equivalent at the state level.
        visible = self._visible_pressure_waiting()
        pool_u, pool_w, pool_by_program, _ = super()._forced_counts(visible, now)
        before_ratio = self._ratio(pool_u, pool_w)
        selected = set(self.selected)
        if before_ratio is not None and before_ratio > self.config.forced_fraction_threshold:
            self.accept_new = False
            self.pending_probe_program = None
            order = getattr(self, "service_order", None)
            if order is not None and any(
                    0 < total < pool_w and forced/total > before_ratio
                    for forced, total in pool_by_program.values()):
                order.prepare_isolation(now)
            while pool_w and pool_u / pool_w > self.config.forced_fraction_threshold:
                candidates = []
                current = pool_u / pool_w
                for program, (forced, total) in pool_by_program.items():
                    if program not in selected or total <= 0 or total == pool_w:
                        continue
                    after = (pool_u - forced) / (pool_w - total)
                    drop = current - after
                    if drop > 0.0:
                        candidates.append(
                            (drop, self.program_order[program], program, forced, total)
                        )
                if not candidates:
                    break
                _, _, program, forced, total = max(candidates)
                selected.remove(program)
                pool_u -= forced
                pool_w -= total
            self._set_selected(selected, 'forced_ratio_drop')
        elif before_ratio is None or before_ratio < self.config.forced_fraction_threshold:
            self.accept_new = True
            self._start_restore_probe(reason='forced_ratio_below_threshold')
        return None


    def _apply_selection_delta(self, added, removed, reason):
        (added, removed) = (set(added) - self.selected, set(removed) & self.selected)
        if not added and (not removed):
            return
        self.selected.difference_update(removed)
        self.selected.update(added)
        self.isolated.update((p for p in self._pending_remembered if p not in self.selected))
        self._pending_remembered.clear()
        self.isolated.difference_update(added)
        self.isolated.update((p for p in removed if p in self.program_order))
        for program in added | removed:
            for request in self._by_program.get(program, {}).values():
                rid = str(request.request_id)
                pressure = self._cached_pressure[rid]
                visible = not pressure or program in self.selected
                previous_visible = self._cached_visible[rid]
                if visible == previous_visible:
                    continue
                self._cached_visible[rid] = visible
                for name in self._locations[rid]:
                    self._visible_counts[name] += int(visible) - int(previous_visible)
                    if visible:
                        self._visible_members[name][rid] = request
                    else:
                        self._visible_members[name].pop(rid, None)
                    self.views[name]._invalidate_order()
            self._update_isolated_pressure(program)
        self.epoch += 1
        self.transition_count += 1

    def _set_selected(self, selected, reason):
        self._apply_selection_delta(selected - self.selected, self.selected - selected, reason)

    def _isolated_with_waiting(self):
        if not self._index_ready:
            return super()._isolated_with_waiting()
        return sorted(self._isolated_pressure, key=lambda p: (self.program_order[p], p))

    def _start_restore_probe(self, reason, *, candidate=None):
        if not self._index_ready:
            return super()._start_restore_probe(reason)
        if self.pending_probe_program is not None:
            return None
        if candidate is not None:
            if candidate not in self._isolated_pressure or candidate in self.selected:
                raise RuntimeError('Chosen restore candidate is no longer isolated pressure')
            self.pending_probe_program = candidate
            self._apply_selection_delta({candidate}, (), reason)
            return candidate
        while self._probe_heap:
            (order, program) = self._probe_heap[0]
            if program in self._isolated_pressure and self.program_order.get(program) == order:
                self.pending_probe_program = program
                self._apply_selection_delta({program}, (), reason)
                return program
            heapq.heappop(self._probe_heap)
        return None


    def on_arrival(self, request):
        program = self.program(request)
        is_new = program not in self.program_order
        self._remember_program(program)
        self.started.update((str(r.request_id) for r in self.scheduler.running))
        self.eligible(request)
        self.arrival_request_touches += 1
        if is_new and self.accept_new:
            self._apply_selection_delta({program}, (), 'new_program_visible')

    def before_schedule(self):
        WaitingPoolGate.before_schedule(self)
        self._ratio_decision(float(self.clock()))
        WaitingPoolGate.before_schedule(self)
        return None

    def _gate_reconcile_before_schedule(self):
        if not self._index_ready:
            return False
        for request in self.scheduler.running:
            rid = str(request.request_id)
            self.started.add(rid)
            if rid in self._registry:
                self._refresh_request(request)
        return True


    def unfinished_request_count(self):
        return len(self.scheduler.running) + sum((len(view._gate_inner) for view in self.views.values()))


    def forget(self, request_id):
        super().forget(request_id)
        if self._index_ready:
            request = self._registry.get(str(request_id))
            if request is not None:
                self._refresh_request(request)

    def on_lifecycle(self, event):
        result = super().on_lifecycle(event)
        program = str(event['program_id'])
        if result['terminal']:
            for request in self._by_program.get(program, {}).values():
                self._refresh_request(request)
            self._pending_remembered.discard(program)
            self._isolated_pressure.discard(program)
        return result
