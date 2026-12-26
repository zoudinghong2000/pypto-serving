# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""Path-Wait visibility and dispatch-based restore-probe confirmation.

The actuator never removes or reinserts requests.  It only hides never-started
requests through ``WaitingPoolGate`` queue views.  Native RUNNING allocation,
chunked prefill, preemption, and prefix lookup remain owned by PyPTO.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any
from .waiting_pool_gate import WaitingPoolGate

def source_fingerprint() -> str:
    """Return the digest of the exact controller source imported at runtime."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

@dataclass(frozen=True)
class PathWaitA24Config:
    mode: str
    descendant_force_ratio: float
    forced_fraction_threshold: float
    schema: str = 'aps-pathwait-a24-v1'

    def __post_init__(self):
        if self.schema != 'aps-pathwait-a24-v1':
            raise ValueError('Unknown PathWait configuration schema')
        if self.mode != 'ratio_isolate_forced':
            raise ValueError('Native PACE requires ratio_isolate_forced')
        for name in ('descendant_force_ratio', 'forced_fraction_threshold'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(name + ' must be finite and in (0, 1]')

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(',', ':')).encode()
        return hashlib.sha256(payload).hexdigest()

class PathWaitA24ProgramGate(WaitingPoolGate):
    """Current ratio visibility and single-Program restore-probe bookkeeping."""
    SCHEMA = 'aps-pathwait-a24-program-gate-v1'

    def __init__(self, scheduler: Any, emit: Any, config: PathWaitA24Config, *, clock: Any=None) -> None:
        path_state = getattr(scheduler, '_pathwait_state', None)
        if path_state is None or path_state.descendant_force_ratio != float(config.descendant_force_ratio):
            raise ValueError('PathWait state and policy force thresholds must match')
        self.config = config
        self.clock = clock or time.monotonic
        self.selected: set[str] = set()
        self.isolated: set[str] = set()
        self.program_order: dict[str, int] = {}
        self._program_seq = 0
        self.accept_new = True
        self.pending_probe_program: str | None = None
        self.last_pressure: dict[str, Any] = {}
        self.decision_count = 0
        self.transition_count = 0
        self.controller_cpu_ns = 0
        self._last_native_full = False
        self._last_native_full_reason: str | None = None
        self._last_scheduled_programs: set[str] = set()
        super().__init__(scheduler, emit)

    @staticmethod
    def program(request: Any) -> str:
        return str(getattr(request, 'job_id', None) or request.request_id)

    def eligible(self, request: Any) -> bool:
        return self._protected(request) or self.program(request) in self.selected


    def _remember_program(self, program: str) -> None:
        if program not in self.program_order:
            self._program_seq += 1
            self.program_order[program] = self._program_seq

    def _all_waiting(self) -> list[Any]:
        by_id: dict[str, Any] = {}
        for view in self.views.values():
            for request in view._gate_inner:
                by_id[str(request.request_id)] = request
        return list(by_id.values())

    def _never_started(self) -> list[Any]:
        return [request for request in self._all_waiting() if not self._protected(request)]

    def _pressure_waiting(self) -> list[Any]:
        return self._never_started()

    def _visible_pressure_waiting(self) -> list[Any]:
        return [request for request in self._pressure_waiting() if self.program(request) in self.selected]

    def _has_visible_pressure_waiting(self) -> bool:
        return bool(self._visible_pressure_waiting())

    def _latch_dispatched(self, dispatched) -> None:
        self.started.update(dispatched)


    def _forced_counts(self, requests: list[Any], now: float) -> tuple[int, int, dict[str, tuple[int, int]], dict[str, str]]:
        counts: dict[str, list[int]] = defaultdict(lambda : [0, 0])
        kinds: dict[str, str] = {}
        state = self.scheduler._pathwait_state
        for request in requests:
            request_id = str(request.request_id)
            program = self.program(request)
            counts[program][1] += 1
            kind = state.forced_kind(request_id, now)
            if kind is not None:
                counts[program][0] += 1
                kinds[request_id] = kind
        frozen = {program: (values[0], values[1]) for (program, values) in counts.items()}
        return (sum((value[0] for value in frozen.values())), sum((value[1] for value in frozen.values())), frozen, kinds)

    @staticmethod
    def _ratio(forced: int, total: int) -> float | None:
        return forced / total if total else None


    def _isolated_with_waiting(self) -> list[str]:
        waiting_programs = {self.program(request) for request in self._pressure_waiting()}
        return sorted(waiting_programs - self.selected, key=lambda program: (self.program_order[program], program))

    def _start_restore_probe(self, reason: str) -> str | None:
        if self.pending_probe_program is not None:
            return None
        candidates = self._isolated_with_waiting()
        if not candidates:
            return None
        program = candidates[0]
        selected = set(self.selected)
        selected.add(program)
        self.pending_probe_program = program
        self._set_selected(selected, reason)
        return program


    def on_lifecycle(self, event: dict[str, Any]) -> dict[str, Any]:
        program = str(event['program_id'])
        terminal = event['operation'] == 'program_terminal'
        was_selected = program in self.selected
        if terminal:
            selected = set(self.selected)
            selected.discard(program)
            self.selected = selected
            self.isolated.discard(program)
            if self.pending_probe_program == program:
                self.pending_probe_program = None
            self.program_order.pop(program, None)
        return {'program_id': program, 'terminal': terminal, 'was_selected': was_selected}


    def after_schedule(self, output: Any) -> None:
        dispatched = {str(rid) for rid, tokens in output.scheduled_tokens.items() if int(tokens) > 0}
        self._latch_dispatched(dispatched)
        self._last_scheduled_programs = {
            self.program(self.scheduler.requests[rid]) for rid in dispatched
            if rid in self.scheduler.requests}
        reason = self.scheduler._aps_waiting_admission_stop_reason
        self._last_native_full_reason = str(reason) if self._has_visible_pressure_waiting() and reason else None
        self._last_native_full = self._last_native_full_reason is not None
        probe = self.pending_probe_program
        if probe is not None:
            if probe in self._last_scheduled_programs:
                self.pending_probe_program = None
            elif self._last_native_full:
                self.pending_probe_program = None
                self.accept_new = False
                self._set_selected(self.selected - {probe}, 'admission_probe_rejected')
        WaitingPoolGate.before_schedule(self)


    def snapshot(self) -> dict[str, Any]:
        result = WaitingPoolGate.snapshot(self)
        result.update(mode='pathwait_a24', controller_mode=self.config.mode,
            pathwait_a24_config=asdict(self.config), pathwait_a24_config_sha256=self.config.fingerprint(),
            pathwait_a24_source_sha256=source_fingerprint(), selected_program_ids=sorted(self.selected),
            isolated_program_ids=sorted(set(self.program_order) - self.selected), accept_new=self.accept_new,
            pending_probe_program=self.pending_probe_program, decision_count=self.decision_count,
            transition_count=self.transition_count, controller_cpu_ns_total=self.controller_cpu_ns,
            last_pressure=dict(self.last_pressure))
        return result
