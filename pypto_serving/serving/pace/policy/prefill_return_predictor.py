# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""Read-only ordinary-R1 preview and bounded, past-only prefill time model.

Uses the actual R1 decision and native waiting-key functions. Predictions are
conditional estimates, not guarantees of allocation or future wall-clock time.
No future outputs, external RPC, reference acquisition or native scheduling.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import math
import statistics
import time
from .context_model import ContextPrefillModel

from .indexed_gate import IndexedRatioGate


@dataclass(frozen=True)
class PrefillReturnConfig:
    cache_s: float = 1.
    lookahead_s: float = 30.
    profile_samples: int = 128
    minimum_samples: int = 4
    minimum_prefill_tokens: int = 256
    context_aware: bool = False
    exit_minimum_slow_s: float | None = None

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in (self.cache_s, self.lookahead_s)):
            raise ValueError('invalid prefill return time parameters')
        if not (0 < self.minimum_samples <= self.profile_samples and self.minimum_prefill_tokens > 0):
            raise ValueError('invalid prefill return profiling parameters')
        if self.exit_minimum_slow_s is not None and (
                not math.isfinite(self.exit_minimum_slow_s) or self.exit_minimum_slow_s < 0):
            raise ValueError('invalid exit slowdown threshold')


class _R1Preview(IndexedRatioGate):
    """Execute the original decision on private selection/probe fields only."""
    def __init__(self, owner):
        self.owner = owner
        self.selected = set(owner.selected)
        self.pending_probe_program = owner.pending_probe_program
        self.accept_new = owner.accept_new
        self.program_order = dict(owner.program_order)
        order = getattr(owner, 'service_order', None)
        self.service_order = order.copy_for(self) if order is not None else None

    def __getattr__(self, name):
        return getattr(self.owner, name)

    def _visible_pressure_waiting(self):
        return [r for r in IndexedRatioGate._visible_pressure_waiting(self)
                if not IndexedRatioGate._protected(self.owner, r)]

    def _set_selected(self, selected, reason):
        self.selected = set(selected)

    def _start_restore_probe(self, reason):
        if self.pending_probe_program is not None:
            return None
        candidates = self.owner._isolated_pressure-self.selected
        if not candidates:
            return None
        program = min(candidates, key=lambda p: (self.program_order[p], p))
        if not self.owner._v3_restore_allowed(program, selected=self.selected, record=False):
            return None
        self.selected.add(program)
        self.pending_probe_program = program
        return program


class PrefillReturnPredictor:
    def __init__(self, config, *, diagnostics=False):
        self.diagnostics_enabled = diagnostics
        self.config = config
        self.reset()

    def reset(self):
        self.samples = deque(maxlen=self.config.profile_samples)
        self.context_model = ContextPrefillModel(self.config.profile_samples, self.config.minimum_samples)
        self.last = None
        self.last_time = None
        self.evaluations = self.cache_hits = self.cpu_ns = self.max_cpu_ns = 0

    def observe(self, work, dt, *, valid, restored):
        if self.config.context_aware:
            self.context_model.observe(work, dt, valid=valid, restored=restored)
        if not valid or restored or dt is None or dt <= 0:
            return
        prefill = pairs = total = 0
        for rid, request, epoch, start, end, prompt, decode in work:
            total += end-start
            if int(request.num_preemptions) != epoch:
                continue
            n = max(0, min(end, prompt)-min(start, prompt))
            prefill += n
            pairs += n*(start+(n+1)/2.)
        # Decode-dominated rounds and acknowledged restore work should not
        # calibrate a cold-prefill cost model. Storage is strictly bounded.
        if prefill >= self.config.minimum_prefill_tokens and prefill >= total/2 and pairs > 0:
            self.samples.append(dt/pairs)

    @staticmethod
    def _normal_protected(gate, request):
        risk = getattr(gate, 'prefill_risk', None)
        row = risk.rows.get(risk.key(gate, request)) if risk is not None and risk.rows else None
        if gate.program(request) in gate._rc_marked or (row is not None and row['paused']):
            return getattr(request.status, 'name', '') in {
                'RUNNING'}
        return IndexedRatioGate._protected(gate, request)

    def forecast(self, gate, now):
        if self.last_time is not None and now-self.last_time < self.config.cache_s:
            self.cache_hits += 1
            return dict(self.last, cached=True)
        begin = time.perf_counter_ns() if self.diagnostics_enabled else 0
        result = self._forecast(gate, now)
        elapsed = time.perf_counter_ns()-begin if self.diagnostics_enabled else 0
        self.evaluations += 1
        self.cpu_ns += elapsed
        self.max_cpu_ns = max(self.max_cpu_ns, elapsed)
        self.last_time = now
        self.last = dict(result, cached=False, evaluated_s=now, evaluation_cpu_ns=elapsed)
        return dict(self.last)

    def _forecast(self, gate, now):
        base = dict(available=False, risk=False, profile_samples=len(self.samples),
            scope='Current RUNNING prefills plus ordinary R1-visible waiting and its next FIFO restore probe; global gamma omitted; marked-call post-add<.9 guard retained. Native total capacity, token budget and concurrency remain. Timing is approximate, not an allocation promise.')
        if len(self.samples) < self.config.minimum_samples:
            return dict(base, reason='insufficient_prefill_profile')
        scheduler = gate.scheduler
        running = [r for r in scheduler.running if not r.is_finished()]
        decodes = sum(int(r.num_computed_tokens) >= int(r.num_prompt_tokens) for r in running)
        if not decodes:
            return dict(base, reason='no_current_decode_work_to_interfere_with')
        if getattr(scheduler, 'decoupled_decode_budget', False):
            chunk = int(getattr(scheduler, 'prefill_token_budget', scheduler.max_num_scheduled_tokens))
        else:
            chunk = int(scheduler.max_num_scheduled_tokens)-decodes
        threshold = int(getattr(scheduler.scheduler_config, 'long_prefill_token_threshold', 0))
        if threshold > 0:
            chunk = min(chunk, threshold)
        if chunk <= 0:
            return dict(base, reason='no_prefill_token_budget')
        preview = _R1Preview(gate)
        IndexedRatioGate._ratio_decision(preview, now)
        state = scheduler._pathwait_state
        remaining = {}
        queue = []
        for rid, request in gate._queue_members.get('waiting', {}).items():
            if request.is_finished() or getattr(request.status, 'name', '') not in {'WAITING', 'PREEMPTED'}:
                continue
            if gate.program(request) not in preview.selected and not self._normal_protected(gate, request):
                continue
            if not gate._v3_restore_allowed(gate.program(request), selected=preview.selected, record=False):
                continue
            tier = state.waiting_tier(rid, now)
            hint = int(scheduler._pathwait_remaining_uncached_prefill(request)) if tier == 3 else 0
            if tier == 3:
                remaining[rid] = hint
            key = state.waiting_key(rid, now, remaining_uncached_prefill=hint, known_tier=tier)
            queue.append((key, gate._queue_ordinals['waiting'][rid], request))
        queue.sort(key=lambda row: (row[0], row[1]))
        slots = max(0, int(scheduler.max_num_running_reqs)-len(running))
        candidates = [r for r in running if int(r.num_computed_tokens) < int(r.num_prompt_tokens)]
        candidates += [r for _, _, r in queue[:slots]]
        coefficient = statistics.median(self.samples)
        elapsed = 0.
        examined = 0
        speed = gate.speed.config.entry_speed
        minimum = (gate.speed.config.minimum_remaining_s if self.config.exit_minimum_slow_s is None
                   else self.config.exit_minimum_slow_s)
        for request in candidates:
            if elapsed > self.config.lookahead_s:
                break
            rid = str(request.request_id)
            prompt = int(request.num_prompt_tokens)
            # A request that cannot fit even alone cannot be the next native
            # admitted prefill. This never relaxes native allocation checks.
            if math.ceil(int(request.num_tokens)/gate.block_size) > scheduler.cache.capacity_blocks:
                continue
            left = remaining.get(rid)
            if left is None:
                left = int(scheduler._pathwait_remaining_uncached_prefill(request))
            if left <= 0:
                continue
            examined += 1
            start = max(0, prompt-left)
            q = min(chunk, left)
            # At context c, a q-token chunk has q*(c+(q+1)/2)
            # attention-pair work. Predict only the tail whose per-step time
            # exceeds 1/entry_speed, with no assumed future output length.
            slow_start = max(float(start), 1./(speed*coefficient*q)-(q+1)/2.)
            slow_start = min(float(prompt), slow_start)
            slow_s = coefficient*(prompt*(prompt+1)-slow_start*(slow_start+1))/2.
            total_s = coefficient*(prompt*(prompt+1)-start*(start+1))/2.
            if self.config.context_aware and self.context_model.available:
                prediction = self.context_model.predict(start, left, chunk, speed)
                slow_s, total_s = prediction['slow_s'], prediction['total_s']
            if slow_s > 0 and slow_s >= minimum:
                return dict(base, available=True, risk=True, reason='predicted_long_slow_prefill',
                    request_id=rid, prompt_tokens=prompt, uncached_prefill_tokens=left,
                    estimated_slow_prefill_s=slow_s, estimated_total_prefill_s=total_s,
                    estimated_work_ahead_s=elapsed, chunk_tokens=q, examined=examined,
                    seconds_per_attention_pair=coefficient,
                    preview_probe_program=preview.pending_probe_program,
                    preview_selected_programs=len(preview.selected))
            elapsed += total_s
        return dict(base, available=True, reason='no_predicted_persistent_interference_in_preview',
            examined=examined, seconds_per_attention_pair=coefficient,
            estimated_work_ahead_s=elapsed, preview_probe_program=preview.pending_probe_program,
            preview_selected_programs=len(preview.selected))
