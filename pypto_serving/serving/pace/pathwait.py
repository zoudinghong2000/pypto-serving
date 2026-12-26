# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only policy state for path-wait/SRF scheduling.

Only causally released metadata is admitted into this state.  In particular,
the parent frontier of a request must already be present in
``completed_path_wait_by_func`` when the request is registered.  The state has
no API for registering a future node or its eventual duration.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


PriorityKey = tuple[Any, ...]


def normalize_parent_frontier(value: object) -> tuple[str, ...] | None:
    """Normalize an explicit direct-parent/LLM-ancestor frontier.

    ``None`` means the metadata was not supplied and is intentionally distinct
    from an empty tuple, which identifies a root request.
    """

    if value is None:
        return None
    if isinstance(value, str):
        raise TypeError("parent_func_calls must be a sequence, not a string")
    try:
        raw = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError("parent_func_calls must be a sequence of strings") from exc
    if any(not isinstance(item, str) or not item for item in raw):
        raise ValueError("parent_func_calls entries must be non-empty strings")
    # A duplicate edge cannot affect path accounting.  Canonicalizing here
    # also makes policy decisions independent of JSON list order.
    return tuple(sorted(set(raw)))


def ratio_bucket(ratio: float, width: float = 0.05) -> int:
    """Return the descending-priority bucket for a bounded wait ratio."""

    if not math.isfinite(ratio):
        raise ValueError("wait ratio must be finite")
    if width <= 0.0 or not math.isfinite(width):
        raise ValueError("bucket width must be finite and positive")
    bounded = min(1.0, max(0.0, ratio))
    # Keep exact decimal boundaries such as 0.10 out of the lower bucket.
    return int(math.floor((bounded + 1e-12) / width))


@dataclass
class RequestPathState:
    request_id: str
    program_id: str
    func_call: str
    parent_frontier: tuple[str, ...]
    parent_path_wait_s: float
    arrival_time: float
    enqueue_order: int
    total_wait_s: float = 0.0
    wait_started_at: float | None = None
    ever_started: bool = False
    resume_kind: str | None = None

    @property
    def is_root(self) -> bool:
        return not self.parent_frontier

    def current_wait_s(self, now: float) -> float:
        current = 0.0
        if self.wait_started_at is not None:
            current = max(0.0, now - self.wait_started_at)
        return self.total_wait_s + current

    def cumulative_path_wait_s(self, now: float) -> float:
        return self.parent_path_wait_s + self.current_wait_s(now)


class PathWaitPolicyState:
    """Causal request accounting shared by Scheduler and CPU-only tests.

    ``inflight`` has one precise meaning: requests that have entered RUNNING at
    least once and have not finished.  It therefore includes currently RUNNING
    requests and PREEMPTED requests, but excludes never-started WAITING ones.
    """

    DECODE_RESUME = "decode"
    PREFILL_RESUME = "prefill"

    def __init__(
        self,
        *,
        max_inflight_per_program: int = 4,
        ratio_bucket_width: float = 0.05,
        root_deadline_s: float = 30.0,
        descendant_force_ratio: float | None = None,
    ) -> None:
        if max_inflight_per_program <= 0:
            raise ValueError("max_inflight_per_program must be positive")
        self.max_inflight_per_program = int(max_inflight_per_program)
        self.ratio_bucket_width = float(ratio_bucket_width)
        self.root_deadline_s = float(root_deadline_s)
        if descendant_force_ratio is not None:
            value = float(descendant_force_ratio)
            if not math.isfinite(value) or not 0.0 < value <= 1.0:
                raise ValueError(
                    "descendant_force_ratio must be in (0,1] when enabled"
                )
            descendant_force_ratio = value
        self.descendant_force_ratio = descendant_force_ratio
        self.requests: dict[str, RequestPathState] = {}
        self.program_arrival: dict[str, float] = {}
        self.inflight_by_program: dict[str, set[str]] = {}
        self.completed_path_wait_by_func: dict[tuple[str, str], float] = {}
        self.completed_at_by_func: dict[tuple[str, str], float] = {}
        self._enqueue_seq = 0

    def program_terminal(self, program_id: str) -> None:
        for key in tuple(self.completed_path_wait_by_func):
            if key[0] == program_id:
                self.completed_path_wait_by_func.pop(key, None)
                self.completed_at_by_func.pop(key, None)


    def register(
        self,
        *,
        request_id: str,
        program_id: str,
        func_call: str | None,
        parent_frontier: object,
        arrival_time: float,
    ) -> RequestPathState:
        if request_id in self.requests:
            raise ValueError(f"duplicate path-wait request: {request_id}")
        if not program_id:
            raise ValueError("path-wait requests require a program_id")
        if not isinstance(func_call, str) or not func_call:
            raise ValueError("path-wait requests require this_func_call")
        parents = normalize_parent_frontier(parent_frontier)
        if parents is None:
            raise ValueError("path-wait requests require parent_func_calls metadata")

        arrival = float(arrival_time)
        is_join = len(parents) > 1
        parent_values: list[float] = []
        missing: list[str] = []
        for parent in parents:
            key = (program_id, parent)
            if key not in self.completed_path_wait_by_func:
                missing.append(parent)
            else:
                wait = self.completed_path_wait_by_func[key]
                if is_join:
                    # Evaluate competing paths at the same child arrival.
                    # A branch that finished earlier also waited for the
                    # join. All paths share this child's subsequent wait and
                    # the Program's elapsed-time denominator.
                    wait += max(0.0, arrival - self.completed_at_by_func[key])
                parent_values.append(wait)
        if missing:
            raise ValueError(
                "parent frontier is not causally complete for "
                f"{request_id}: {sorted(missing)}"
            )

        self.program_arrival[program_id] = min(
            arrival,
            self.program_arrival.get(program_id, arrival),
        )
        self._enqueue_seq += 1
        state = RequestPathState(
            request_id=request_id,
            program_id=program_id,
            func_call=func_call,
            parent_frontier=parents,
            parent_path_wait_s=min(parent_values, default=0.0),
            arrival_time=arrival,
            enqueue_order=self._enqueue_seq,
            wait_started_at=arrival,
        )
        self.requests[request_id] = state
        return state


    def can_enter_running(self, request_id: str) -> bool:
        state = self.requests[request_id]
        if state.ever_started:
            return True
        return (
            len(self.inflight_by_program.get(state.program_id, ()))
            < self.max_inflight_per_program
        )

    def enter_running(self, request_id: str, now: float) -> RequestPathState:
        state = self.requests[request_id]
        if not self.can_enter_running(request_id):
            raise RuntimeError(
                f"program {state.program_id} reached max_inflight_per_program="
                f"{self.max_inflight_per_program}"
            )
        if state.wait_started_at is not None:
            state.total_wait_s += max(0.0, float(now) - state.wait_started_at)
            state.wait_started_at = None
        if not state.ever_started:
            state.ever_started = True
            self.inflight_by_program.setdefault(state.program_id, set()).add(
                request_id
            )
        state.resume_kind = None
        return state

    def preempt(
        self, request_id: str, now: float, *, was_decode: bool
    ) -> RequestPathState:
        state = self.requests[request_id]
        if not state.ever_started or state.wait_started_at is not None:
            raise RuntimeError(f"request is not running: {request_id}")
        state.wait_started_at = float(now)
        state.resume_kind = (
            self.DECODE_RESUME if was_decode else self.PREFILL_RESUME
        )
        return state

    def waiting_key(
        self,
        request_id: str,
        now: float,
        *,
        remaining_uncached_prefill: int,
        known_tier: int | None = None,
    ) -> PriorityKey:
        state = self.requests[request_id]
        wait_start = (
            state.wait_started_at
            if state.wait_started_at is not None
            else state.arrival_time
        )
        tier = self.waiting_tier(request_id, now) if known_tier is None else known_tier
        if tier == 0:
            return (0, 0, 0, wait_start, request_id)
        if tier == 1:
            return (1, 0, 0, wait_start, request_id)
        if tier == 2:
            # A24 combines overdue roots and high-ratio descendants in one
            # strict forced tier.  Once enabled, that tier is stable FIFO by
            # the original causal enqueue order and cannot be re-sorted by
            # remaining prefill.  With the feature disabled, preserve A23's
            # byte-for-byte key semantics.
            forced_order = (
                float(state.enqueue_order)
                if self.descendant_force_ratio is not None
                else state.arrival_time
            )
            return (2, 0, 0, forced_order, request_id)

        ratio = self.waiting_ratio(request_id, now)
        bucket = ratio_bucket(ratio, self.ratio_bucket_width)
        remaining = max(0, int(remaining_uncached_prefill))
        return (3, -bucket, remaining, state.arrival_time, request_id)

    def waiting_tier(self, request_id: str, now: float) -> int:
        """Return the strict waiting tier without doing a cache lookup."""

        state = self.requests[request_id]
        if state.resume_kind == self.DECODE_RESUME:
            return 0
        if state.resume_kind == self.PREFILL_RESUME:
            return 1
        root_age = max(0.0, float(now) - state.arrival_time)
        if state.is_root and root_age >= self.root_deadline_s:
            return 2
        if (
            not state.is_root
            and not state.ever_started
            and self.descendant_force_ratio is not None
            and self.waiting_ratio(request_id, now)
            > self.descendant_force_ratio
        ):
            return 2
        return 3

    def waiting_ratio(self, request_id: str, now: float) -> float:
        """Return the existing Program critical-path waiting ratio.

        This is intentionally not a service-time slowdown.  Roots keep their
        fixed 30-second denominator; descendants use elapsed Program lifetime.
        The raw value is returned so strict A24 threshold tests are not affected
        by the display bucket's [0, 1] clamp.
        """

        state = self.requests[request_id]
        if state.is_root:
            denominator = self.root_deadline_s
        else:
            denominator = max(
                1e-9,
                float(now) - self.program_arrival[state.program_id],
            )
        return state.cumulative_path_wait_s(float(now)) / denominator

    def forced_kind(self, request_id: str, now: float) -> str | None:
        """Classify a never-started forced request for controller telemetry."""

        state = self.requests[request_id]
        if state.ever_started:
            return None
        if state.is_root:
            return (
                "root_deadline"
                if max(0.0, float(now) - state.arrival_time)
                >= self.root_deadline_s
                else None
            )
        if (
            self.descendant_force_ratio is not None
            and self.waiting_ratio(request_id, now)
            > self.descendant_force_ratio
        ):
            return "descendant_ratio"
        return None


    def finish(self, request_id: str, now: float) -> float:
        state = self.requests[request_id]
        path_wait = state.cumulative_path_wait_s(float(now))
        key = (state.program_id, state.func_call)
        self.completed_path_wait_by_func[key] = max(
            path_wait,
            self.completed_path_wait_by_func.get(key, 0.0),
        )
        self.completed_at_by_func[key] = max(
            float(now),
            self.completed_at_by_func.get(key, -math.inf),
        )
        inflight = self.inflight_by_program.get(state.program_id)
        if inflight is not None:
            inflight.discard(request_id)
            if not inflight:
                self.inflight_by_program.pop(state.program_id, None)
        return path_wait

    def forget(self, request_id: str) -> None:
        state = self.requests.pop(request_id, None)
        if state is not None:
            inflight = self.inflight_by_program.get(state.program_id)
            if inflight is not None:
                inflight.discard(request_id)
                if not inflight:
                    self.inflight_by_program.pop(state.program_id, None)
