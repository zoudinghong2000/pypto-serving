# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""Cause-specific enhancement exit; entry confirmation remains unchanged."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class AdaptiveExitConfig:
    enabled: bool = True
    adaptive_confirmation: bool = False
    base_confirmation_s: float = 50.
    short_reentry_s: float = 120.
    forecast_enabled: bool = True

    def __post_init__(self):
        if not all(math.isfinite(v) and v > 0 for v in
                   (self.base_confirmation_s, self.short_reentry_s)):
            raise ValueError('invalid V3 exit confirmation')


class AdaptiveExitGuard:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.active = self.cpu_affected = self.speed_affected = False
        self.multiplier = 1
        self.last_exit = self.cpu_healthy_since = self.previous_time = None
        self.last_exit_cpu_affected = False
        self.last = {}

    def observe(self, now, *, alarm, cpu_healthy, speed_healthy, raw_clear,
                speed_seen, cpu_seen=False, valid=True, forecast=None):
        if self.previous_time is not None and now < self.previous_time:
            raise ValueError('V3 exit clock moved backwards')
        self.previous_time = now
        before = self.active
        reentry = False
        if alarm and not self.active:
            # Only actual CPU-caused enhancement reentry grows CPU's exit W.
            reentry = bool(cpu_seen and self.last_exit_cpu_affected and self.last_exit is not None and
                           now - self.last_exit <= self.config.short_reentry_s)
            if reentry and self.config.adaptive_confirmation:
                self.multiplier += 1
            self.active = True
            self.cpu_affected = self.speed_affected = False
            self.cpu_healthy_since = None
        if self.active:
            self.cpu_affected |= bool(cpu_seen)
            self.speed_affected |= bool(speed_seen)
        if not self.active or not valid or not cpu_healthy:
            self.cpu_healthy_since = None
        elif self.cpu_healthy_since is None:
            self.cpu_healthy_since = now
        required = (self.config.base_confirmation_s * self.multiplier
                    if self.cpu_affected and self.config.adaptive_confirmation else 0.)
        cpu_ready = (not self.cpu_affected or (valid and cpu_healthy and
            self.cpu_healthy_since is not None and
            now - self.cpu_healthy_since >= required))
        ready = bool(self.active and valid and raw_clear and speed_healthy and cpu_ready)
        prediction = None
        if ready and self.speed_affected and self.config.forecast_enabled:
            prediction = forecast() if forecast is not None else dict(available=False, risk=False)
        veto = bool(prediction and prediction['risk'])
        if ready and not veto:
            self.active = False
            self.last_exit = now
            self.last_exit_cpu_affected = self.cpu_affected
        self.last = dict(enabled=self.config.enabled, active_before=before,
            active=self.active, time_s=now,
            action='enable' if self.active and not before else 'disable' if before and not self.active else 'hold',
            multiplier=self.multiplier, required_confirmation_s=required,
            healthy_since_s=self.cpu_healthy_since, cpu_healthy=cpu_healthy,
            speed_healthy=speed_healthy, cpu_affected=self.cpu_affected,
            speed_affected=self.speed_affected, short_reentry=reentry,
            short_reentry_s=self.config.short_reentry_s, last_exit_s=self.last_exit,
            ready_without_forecast=ready, forecast_veto=veto, prediction=prediction,
            confirmation_scope='CPU_exit_only', entry_confirmation_modified=False)
        return dict(self.last)
