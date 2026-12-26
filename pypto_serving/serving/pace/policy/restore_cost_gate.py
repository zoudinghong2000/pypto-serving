# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""RC1: unchanged R1 decisions until measured restoration becomes expensive."""
from collections import deque
from dataclasses import asdict

from .indexed_gate import IndexedRatioGate
from .kv_demand_gate import DemandSnapshot, KVDemandGate
from .kv_utilization import KVUtilizationSignal
from .restore_cost_telemetry import RestoreCostTelemetry
from .restore_cost_window import RestoreCostWindow
from .prefill_speed_signal import PrefillSpeedSignal
from .v3_exit import AdaptiveExitGuard
from .prefill_return_predictor import PrefillReturnPredictor
from .prefill_risk import PrefillRisk
from .root_service_order import RootServiceOrder


class RestoreCostGate(KVDemandGate):
    POLICY = 'rc1-prefill-risk-v3'

    def __init__(self, scheduler, emit, config, *, clock=None, restore_config=None):
        if config.mode != 'ratio_isolate_forced':
            raise ValueError('RC1 requires the R1 single-probe ratio controller')
        settings = scheduler.pace_config
        self.restore_config = restore_config or settings.restore_cost
        self.cost = RestoreCostWindow(self.restore_config)
        self.speed = PrefillSpeedSignal(settings.prefill_speed, scheduler=scheduler)
        self.exit_guard = AdaptiveExitGuard(settings.exit_guard)
        self.kv_util = KVUtilizationSignal(settings.kv_util, self.exit_guard.config)
        self.return_predictor = PrefillReturnPredictor(settings.return_predictor, diagnostics=settings.diagnostics)
        self.prefill_risk = PrefillRisk(diagnostics=settings.diagnostics)
        self._v3_large_prefill_programs = set()
        self._v3_guard_last = {}
        self._v3_guard_checks = self._v3_guard_vetoes = 0
        self.telemetry = RestoreCostTelemetry()
        self._rc_marked = set()
        self._rc_r1_scope = self._rc_suppress_probe = False
        self._rc_layered_accept_new = True
        self._rc_r1_removed_this_round = False
        self._rc_history = deque(maxlen=262144)
        self._rc_sequence = 0
        self._rc_drained = False
        self.service_order = None
        super().__init__(scheduler, emit, config, clock=clock,
                         gamma=self.restore_config.gamma_high,
                         preempt_on_isolation=True,
                         hysteresis_low=self.restore_config.gamma_low,
                         victim_order=self.restore_config.victim_order)
        self.hysteresis_low = self.restore_config.gamma_low
        self.victim_order = self.restore_config.victim_order
        self.preempt_on_isolation = True
        self.soft_isolation = False
        self.service_order = RootServiceOrder(self) if scheduler.pace_config.root_service_order else None

    @property
    def enhancement_active(self):
        return (self.cost.active or self.speed.active or self.exit_guard.active
                or bool(self.kv_util and self.kv_util.active))

    def forget(self, request_id):
        self.prefill_risk.forget(self, request_id, float(self.clock()))
        self.speed.terminal(request_id, float(self.clock()))
        self.speed.confirmed.pop(str(request_id), None)
        self.speed.current.pop(str(request_id), None)
        return super().forget(request_id)

    def _protected(self, request):
        # Native asynchronous completion can finish a request while its
        # preempted queue entry is still indexed. forget() has already retired
        # its path identity before the index refresh; terminal work cannot be
        # pressure and must not attempt a logical-call lookup.
        if request.is_finished():
            return True
        if self.prefill_risk.rows:
            key = self.prefill_risk.key(self, request)
            row = self.prefill_risk.rows.get(key)
            if row is not None and row['paused']:
                return getattr(request.status, 'name', '') in {
                    'RUNNING'}
        if self.enhancement_active or self.program(request) in self._rc_marked:
            return getattr(getattr(request, 'status', None), 'name', None) in {
                'RUNNING'}
        return IndexedRatioGate._protected(self, request)

    def _refresh_rc_members(self, programs=None):
        if not getattr(self, '_index_ready', False):
            return
        for request in list(self._registry.values()):
            if programs is None or self.program(request) in programs:
                self._refresh_request(request)

    def _visible_pressure_waiting(self):
        visible = IndexedRatioGate._visible_pressure_waiting(self)
        if self._rc_r1_scope:
            # Immediate preemption needs stricter visibility, but must not
            # silently expand the original R1 beta population to started work.
            return [r for r in visible if not IndexedRatioGate._protected(self, r)]
        return visible

    def _r1_decision(self, now, *, suppress_probe=False):
        self._rc_r1_scope, self._rc_suppress_probe = True, suppress_probe
        try:
            return IndexedRatioGate._ratio_decision(self, now)
        finally:
            self._rc_r1_scope = self._rc_suppress_probe = False

    def _r1_allows_probe(self, now):
        visible = [r for r in IndexedRatioGate._visible_pressure_waiting(self)
                   if not IndexedRatioGate._protected(self, r)]
        forced, total, _, _ = self._forced_counts(visible, now)
        ratio = self._ratio(forced, total)
        return ratio is None or ratio < self.config.forced_fraction_threshold

    def _ratio_decision(self, now):
        self.prefill_risk.reconcile(self, now)
        if self.service_order is not None:
            self.service_order.before(now)
        observer = self._waiting_ratio_observer
        observing = observer.enabled
        if observing:
            before_selected, before_probe = set(self.selected), self.pending_probe_program
            observer.before(self, now)
            rows = observer.pending[2]
            before_total = sum(bool(flags & 2 and flags & 4) for _, _, flags in rows)
            before_forced = sum(bool(flags & 2 and flags & 4 and flags & 16) for _, _, flags in rows)
            # One observation surrounds the entire composite decision. The
            # inherited gamma pass must not create an extra intermediate row.
            observer.enabled = False
        try:
            result = self._rc_policy_decision(now)
        finally:
            observer.enabled = observing
        if observing:
            visible_after = [flags for index, _, flags in rows if flags & 2
                             and observer.requests[index][1] in self.selected]
            after_total = len(visible_after)
            after_forced = sum(bool(flags & 16) for flags in visible_after)
            action = ('isolate' if before_selected - self.selected else
                      'restore_probe' if self.pending_probe_program is not None
                      and self.pending_probe_program != before_probe else 'hold')
            self._last_ratio_decision = dict(
                time_s=now, visible_forced_before=before_forced,
                visible_waiting_before=before_total, denominator=before_total,
                visible_forced_after=after_forced, visible_waiting_after=after_total,
                action=action)
            observer.after(self)
        return result

    def _rc_policy_decision(self, now):
        # No allocation or eviction occurs between selection and probe rechecks.
        # Never let a snapshot survive into dispatch or another decision.
        self._step_demand = DemandSnapshot({})
        try:
            return self._select_and_check_probes(now)
        finally:
            self._step_demand = None

    def _select_and_check_probes(self, now):
        self._rc_r1_removed_this_round = False
        if self._batch_kv_priority is not None:
            self._batch_kv_priority.reassign_sorting_batches(self, now)
        if not self.enhancement_active:
            result = self._r1_decision(now)
        else:
            layered = self.restore_config.variant == 'r1_plus_gamma'
            if layered:
                # R1 can remove Programs first. Defer its restore trial so the
                # gamma pass can check it before making anyone visible.
                selected_before_r1 = set(self.selected)
                probe_before_r1 = self.pending_probe_program
                probe_ids_before_r1 = set(self._probe_request_ids)
                self._r1_decision(now, suppress_probe=True)
                self._rc_r1_removed_this_round = bool(selected_before_r1 - self.selected)
                # The baseline pressure pass clears its trial latch on an
                # isolation burst. A retained gamma trial still needs native
                # acceptance/rejection; clearing it would bypass that check.
                if probe_before_r1 is not None and probe_before_r1 in self.selected:
                    self.pending_probe_program = probe_before_r1
                    self._probe_request_ids = probe_ids_before_r1
                self._rc_layered_accept_new = self.accept_new
            result = KVDemandGate._ratio_decision(self, now)
            if layered:
                self.accept_new = self._rc_layered_accept_new and self.pending_probe_program is None
        # A pending probe can outlive one round or gain a new sibling.
        # Recheck paused marked work before native allocation in either mode.
        for program in sorted(self.prefill_risk.paused_programs() & self.selected,
                              key=lambda p: self.program_order[p]):
            if not self._v3_restore_allowed(program):
                self._rc_marked.add(program)
                self._set_selected(self.selected - {program}, 'v3_risk_restore_veto')
                if self.pending_probe_program == program:
                    self.pending_probe_program = None
                self.accept_new = False
        if self.pending_probe_program is None:
            self._probe_request_ids.clear()
        return result

    def _oldest_restore_candidate(self):
        if self.enhancement_active and self.restore_config.variant == 'r1_plus_gamma':
            if self._rc_r1_removed_this_round or not self._r1_allows_probe(float(self.clock())):
                return None
        return KVDemandGate._oldest_restore_candidate(self)

    def _v3_restore_allowed(self, program, *, selected=None, record=True, demand=None):
        if program not in self.prefill_risk.paused_programs():
            return True
        selected = self.selected if selected is None else selected
        members = set(selected) | {program}
        demand = self._demand_for(members, demand)
        blocks = demand.blocks(members)
        program_blocks = demand.blocks({program})
        low = self.hysteresis_low * self.capacity_blocks
        large = program_blocks >= low
        singleton = self._singleton_demand_exception(demand, selected, program)
        allowed = blocks < low or singleton
        if record:
            if large:
                self._v3_large_prefill_programs.add(program)
            else:
                self._v3_large_prefill_programs.discard(program)
            if self.diagnostics_enabled:
                self._v3_guard_checks += 1
                self._v3_guard_vetoes += int(not allowed)
                self._v3_guard_last = dict(time_s=float(self.clock()), program=program,
                    post_add_blocks=blocks, capacity_blocks=self.capacity_blocks,
                    post_add_ratio=blocks/self.capacity_blocks, allowed=allowed,
                    enhanced=self.enhancement_active, program_blocks=program_blocks,
                    singleton_demand_exception=singleton)
        return allowed

    def _singleton_demand_exception(self, demand, selected, program=None):
        if program is not None:
            # Entry and pending-probe rechecks use the same current demand.
            # Do not mutate marks during read-only exit prediction.
            return (program in self.prefill_risk.paused_programs()
                and demand.blocks({program}) >= self.hysteresis_low * self.capacity_blocks
                and demand.blocks(set(selected) - {program}) == 0)
        # Real dispatch re-arms the original alarm and unpauses the risk row.
        # Keep its marked Program progressing while it is the sole KV owner;
        # shared blocks must not hide another Program's positive demand.
        return any(demand.has_program(p) and demand.blocks(set(selected) - {p}) == 0
                   and (self.kv_util is None or not self.kv_util.raised
                        or demand.blocks({p}) >= self.hysteresis_low * self.capacity_blocks)
                   for p in self._v3_large_prefill_programs & set(selected))

    def _start_restore_probe(self, reason, *, candidate=None):
        if self._rc_suppress_probe:
            return None
        chosen_head = candidate is not None
        if not chosen_head:
            candidate = self._oldest_restore_candidate()
        if candidate is not None and not self._v3_restore_allowed(candidate):
            self.accept_new = False
            return None
        program = (IndexedRatioGate._start_restore_probe(self, reason, candidate=candidate)
            if chosen_head else IndexedRatioGate._start_restore_probe(self, reason))
        if program is not None and not self._probe_request_ids:
            self._probe_request_ids = {
                rid for rid in self._by_program.get(program, {})
                if self._cached_pressure.get(rid, False)}
        return program

    def _apply_selection_delta(self, added, removed, reason):
        self.return_predictor.last_time = None
        removed = set(removed)
        if self.enhancement_active:
            self._rc_marked.update(removed & self.selected)
        return super()._apply_selection_delta(added, removed, reason)

    def preempt_isolated_running(self, timestamp):
        if not self.enhancement_active:
            return []
        self._rc_marked.update(self.program(r) for r in self.scheduler.running
                               if self.program(r) not in self.selected)
        preempted = KVDemandGate.preempt_isolated_running(self, timestamp)
        for request in preempted:
            self.prefill_risk.pause(self, request, float(self.clock()))
        return preempted

    def after_schedule(self, output):
        if self.service_order is not None:
            self.service_order.dispatched(output, float(self.clock()))
        probe = self.pending_probe_program
        probe_ids = set(self._probe_request_ids)
        if self.enhancement_active:
            result = KVDemandGate.after_schedule(self, output)
            if self.restore_config.variant == 'r1_plus_gamma':
                self.accept_new = self._rc_layered_accept_new and self.pending_probe_program is None
        elif probe is not None and probe in self._rc_marked:
            # Preserve the stricter handoff of enhancement-preempted work until
            # its own native trial succeeds; a running sibling is not proof.
            self.pending_probe_program = None
            result = IndexedRatioGate.after_schedule(self, output)
            dispatched = {str(rid) for rid, n in output.scheduled_tokens.items() if int(n) > 0}
            if dispatched & probe_ids:
                self._probe_request_ids.clear()
            elif self._last_native_full:
                self._set_selected(self.selected - {probe}, 'rc1_restore_rejected_native')
                self._probe_request_ids.clear()
                self.accept_new = False
            else:
                self.pending_probe_program = probe
        else:
            result = IndexedRatioGate.after_schedule(self, output)
        if probe is not None and self.pending_probe_program is None and probe in self.selected:
            if probe in self._rc_marked:
                self._rc_marked.remove(probe)
                self._refresh_rc_members({probe})
        self.prefill_risk.reconcile(self, float(self.clock()))
        before = self.enhancement_active
        self.speed.dispatched(output, self.scheduler.requests)
        resumed = self.prefill_risk.resume_dispatched(self, output, float(self.clock()))
        if resumed:
            self.exit_guard.observe(float(self.clock()), alarm=True, cpu_seen=self.cost.active,
                speed_seen=True, cpu_healthy=not self.cost.active, speed_healthy=False,
                raw_clear=False)
            if not before:
                self._rc_marked.update(self.program_order.keys() - self.selected)
                self._refresh_rc_members()

        self.telemetry.dispatched(output)
        return result

    def observe_model_step(self, scheduler_output, completion):
        restored, generated, valid = self.telemetry.completed(scheduler_output, completion)
        before = self.enhancement_active
        now = float(self.clock())
        entry = self.speed.pending.get(id(scheduler_output))
        work = entry[1] if entry is not None else ()
        interval = None if self.speed.previous_time is None else now-self.speed.previous_time
        result = self.cost.observe(now, restored, generated, valid=valid)
        speed = self.speed.completed(scheduler_output, completion, now, valid=valid, restored=restored)
        self.prefill_risk.remember_targets(self, now)
        self.prefill_risk.reconcile(self, now)
        if completion.committed is not None:
            work = [row for row in work if row[0] in completion.committed]
        self.return_predictor.observe(work, interval, valid=valid, restored=restored)
        cpu_active, cpu_action = result['active'], result['action']
        previous_gamma_steps = self.kv_util.gamma_steps if self.kv_util is not None else 0
        if self.kv_util is not None:
            self.kv_util.observe(self, now, enhanced=bool(before), valid=valid)
        alarm = bool(cpu_active or self.speed.active or (self.kv_util and self.kv_util.active))
        cpu_affected = cpu_active or self.exit_guard.cpu_affected
        cpu_healthy = (not cpu_affected or (result['ratio'] is not None and
            result['reliable_window'] and result['ratio'] < self.restore_config.low))
        exit_status = self.exit_guard.observe(now, alarm=alarm,
            cpu_healthy=cpu_healthy, speed_healthy=not self.speed.active,
            raw_clear=not alarm, speed_seen=self.speed.active,
            cpu_seen=cpu_active, valid=valid,
            forecast=lambda: self.return_predictor.forecast(self, now))
        after = self.enhancement_active
        if self.kv_util is not None:
            if before and not after:
                self.kv_util.end_episode(now)
            if self.kv_util.gamma_steps != previous_gamma_steps:
                delta = .1 * self.kv_util.gamma_steps
                self.hysteresis_low = round(self.restore_config.gamma_low + delta, 10)
                self.gamma = round(self.restore_config.gamma_high + delta, 10)
            if self.diagnostics_enabled:
                result.update(kv_util=self.kv_util.status(), gamma_low=self.hysteresis_low, gamma_high=self.gamma)
        if self.diagnostics_enabled:
            result.update(cpu_active=cpu_active, cpu_action=cpu_action, speed=speed,
                exit_guard=exit_status, risk_marked=len(self.prefill_risk.rows),
                risk_guard=dict(self._v3_guard_last),
                active_before=before, active=after,
                action='enable' if after and not before else 'disable' if before and not after else 'hold')
        if before != after:
            # A pending trial belongs to the old policy. Roll it back once;
            # the next schedule creates one trial under the new policy.
            if self.pending_probe_program is not None:
                self._cancel_probe('rc1_policy_transition_cancel_probe')
            if self.enhancement_active:
                self._rc_marked.update(self.program_order.keys() - self.selected)
            self._refresh_rc_members()
        if self.diagnostics_enabled:
            self._rc_sequence += 1
            self._rc_history.append(dict(sequence=self._rc_sequence,
                                         step_restored_tokens=restored,
                                         step_generated_tokens=generated, **result))

    def on_arrival(self, request):
        self.return_predictor.last_time = None
        if self._rc_drained:
            if not self.telemetry.drained():
                raise RuntimeError('previous phase still has unresolved dispatch acknowledgements')
            self.cost.reset()
            if self.kv_util is not None:
                self.kv_util = KVUtilizationSignal(self.kv_util.config, self.exit_guard.config)
                self.hysteresis_low, self.gamma = self.restore_config.gamma_low, self.restore_config.gamma_high
            self.speed.reset()
            self.exit_guard.reset()
            self.return_predictor.reset()
            self.prefill_risk = PrefillRisk(diagnostics=self.scheduler.pace_config.diagnostics)
            self._v3_large_prefill_programs.clear()
            self._v3_guard_last = {}
            self._rc_marked.clear()
            self._rc_drained = False
            if self.service_order is not None:
                self.service_order = RootServiceOrder(self)
        self.prefill_risk.arrival(self, request)
        result = super().on_arrival(request)
        if self.service_order is not None:
            self.service_order.register(request)
        return result

    def on_lifecycle(self, event):
        self.return_predictor.last_time = None
        result = super().on_lifecycle(event)
        if result['terminal']:
            self._rc_marked.discard(str(event['program_id']))
            self._v3_large_prefill_programs.discard(str(event['program_id']))
            self.prefill_risk.terminal_program(str(event['program_id']))
        if not self.program_order and not self._live_requests:
            self._rc_drained = True
        return result

    def restore_cost_trace_export(self, after_sequence=0):
        first = self._rc_history[0]['sequence'] if self._rc_history else self._rc_sequence + 1
        if not 0 <= after_sequence <= self._rc_sequence:
            raise ValueError('invalid restore-cost trace cursor')
        return dict(schema='aps-restore-cost-rc1-v1', enabled=self.diagnostics_enabled, config=asdict(self.restore_config),
                    last_sequence=self._rc_sequence,
                    missing_requested_events=max(0, first - after_sequence - 1),
                    events=[dict(r) for r in self._rc_history if r['sequence'] > after_sequence])

    def snapshot(self):
        result = super().snapshot()
        result['diagnostics'] = dict(enabled=self.diagnostics_enabled,
            setting='PaceConfig.diagnostics', captured_at_construction=True)
        result["root_service_order"] = self.service_order.snapshot() if self.service_order is not None else {"enabled": False}
        result['prefill_speed_policy'] = dict(config=asdict(self.speed.config),
            active=self.speed.active, last=dict(self.speed.last),
            pending_steps=len(self.speed.pending), enhancement_active=self.enhancement_active)
        result['adaptive_exit_policy'] = dict(config=asdict(self.exit_guard.config),
            active=self.exit_guard.active, last=dict(self.exit_guard.last),
            prediction_config=asdict(self.return_predictor.config),
            forecast_evaluations=self.return_predictor.evaluations,
            forecast_cache_hits=self.return_predictor.cache_hits,
            forecast_cpu_ns=self.return_predictor.cpu_ns,
            forecast_max_cpu_ns=self.return_predictor.max_cpu_ns,
            retained_prefill_profile_samples=len(self.return_predictor.samples))
        result['prefill_risk_policy'] = dict(version='V3',
            restore_ratio_upper_exclusive=self.hysteresis_low,
            guard_all_modes=True, rearm_on_actual_dispatch=True,
            fixed_program_order=False, guard_checks=self._v3_guard_checks,
            guard_vetoes=self._v3_guard_vetoes, last_guard=dict(self._v3_guard_last),
            **self.prefill_risk.snapshot())
        result['restore_cost_policy'] = dict(
            policy=self.POLICY, variant=self.restore_config.variant, **self.cost.status(),
            retained_enhancement_isolation=sorted(self._rc_marked),
            output_measurement='accepted new_token_ids from native EngineCoreOutputs',
            restore_measurement='completed CPU-source logical token coverage; not DMA time',
            unresolved_async_loads=0,
            retained_observations=len(self._rc_history), sequence=self._rc_sequence)
        if self.kv_util is not None:
            result['kv_utilization_policy'] = dict(config=asdict(self.kv_util.config),
                gamma_low=self.hysteresis_low, gamma_high=self.gamma, **self.kv_util.status())
        return result
