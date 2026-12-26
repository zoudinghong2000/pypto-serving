# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""Past-only restore/output window and a time-confirmed Schmitt trigger."""
from collections import deque
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class RestoreCostConfig:
    window_s: float = 50.
    high: float = 40.
    low: float = 10.
    confirmation_s: float = 50.
    gamma_high: float = 1.
    gamma_low: float = .9
    victim_order: str = 'newest_arrival'
    variant: str = 'gamma_only'

    def __post_init__(self):
        numbers = (self.window_s, self.high, self.low, self.confirmation_s,
                   self.gamma_high, self.gamma_low)
        if not all(math.isfinite(v) for v in numbers):
            raise ValueError('restore-cost parameters must be finite')
        if not (self.window_s > 0 and self.confirmation_s >= 0
                and 0 <= self.low < self.high
                and 0 < self.gamma_low < self.gamma_high):
            raise ValueError('invalid restore-cost thresholds or windows')
        if self.variant not in {'gamma_only', 'r1_plus_gamma'}:
            raise ValueError('unknown restore-cost enhancement variant')
        if self.victim_order not in {'longest_wait', 'newest_arrival'}:
            raise ValueError('unsupported enhancement victim order')


class RestoreCostWindow:
    def __init__(self, config):
        self.config = config
        self.active = False
        self.reset()

    def reset(self):
        self.active = False
        self.points = deque()
        self.restored = self.generated = self.invalid = 0
        self.candidate = None
        self.candidate_since = None
        self.last = {}

    def _clear_candidate(self):
        self.candidate = self.candidate_since = None

    def observe(self, now, restored, generated, *, valid=True):
        if not math.isfinite(now):
            raise ValueError('non-finite observation time')
        if any(type(v) is not int or v < 0 for v in (restored, generated)):
            raise ValueError('token deltas must be nonnegative integers')
        if self.points and now < self.points[-1][0]:
            raise ValueError('observation clock moved backwards')
        if not self.points:
            self.points.append((now, 0, 0, 0))
        self.restored += restored
        self.generated += generated
        self.invalid += int(not valid)
        self.points.append((now, self.restored, self.generated, self.invalid))
        boundary = now - self.config.window_s
        while len(self.points) > 1 and self.points[1][0] <= boundary:
            self.points.popleft()
        t0, r0, g0, bad0 = self.points[0]
        dr, dg = self.restored - r0, self.generated - g0
        complete = t0 <= boundary
        reliable = self.invalid == bad0
        ratio = dr / dg if complete and reliable and dg > 0 else None
        before = self.active
        direction = ('enable' if not self.active and ratio is not None and ratio > self.config.high
                     else 'disable' if self.active and ratio is not None and ratio < self.config.low
                     else None)
        action = 'hold'
        if direction is None:
            self._clear_candidate()
        else:
            if direction != self.candidate:
                self.candidate = direction
                self.candidate_since = now
            if now - self.candidate_since >= self.config.confirmation_s:
                self.active = direction == 'enable'
                action = direction
                self._clear_candidate()
        self.last = dict(time_s=now, window_start_observed_s=t0,
                         requested_window_s=self.config.window_s,
                         restored_tokens=dr, generated_tokens=dg,
                         complete_window=complete, reliable_window=reliable,
                         ratio=ratio, active_before=before, active=self.active,
                         action=action, candidate=self.candidate,
                         candidate_since_s=self.candidate_since)
        return dict(self.last)

    def status(self):
        return dict(config=asdict(self.config), active=self.active,
                    cumulative_restored_tokens=self.restored,
                    cumulative_generated_tokens=self.generated,
                    invalid_observations=self.invalid, last=dict(self.last))
