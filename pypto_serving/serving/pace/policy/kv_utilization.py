# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# PACE-derived policy; original source hashes are recorded in NATIVE_POLICY_IMPORT.json.
"""Observe physical KV occupancy and the current KV demand of all live Programs."""
from collections import deque
from dataclasses import InitVar, dataclass
import math
from statistics import fmean
from typing import Optional


@dataclass(frozen=True)
class KVUtilizationConfig:
    entry_ratio: float = .80
    # Old launch records may carry the retired 90% exit setting.
    exit_ratio: InitVar[Optional[float]] = None
    target_ratio: float = .95
    sample_s: float = 1.
    confirmation_s: float = 10.
    dynamic_gamma: bool = False
    recovery_ratio: float = .97
    demand_ratio: float = .95
    entry_growth_ratio: float = .03
    dynamic_gamma_all_causes: bool = False

    def __post_init__(self, exit_ratio):
        if not (0 < self.entry_ratio < self.target_ratio < self.recovery_ratio <= 1
                and (exit_ratio is None or self.entry_ratio < exit_ratio <= self.target_ratio)
                and self.entry_ratio < self.demand_ratio <= 1
                and 0 <= self.entry_growth_ratio <= 1
                and 0 < self.sample_s <= self.confirmation_s
                and math.isfinite(self.confirmation_s)
                and type(self.dynamic_gamma) is bool
                and type(self.dynamic_gamma_all_causes) is bool):
            raise ValueError('invalid KV utilization configuration')


class KVUtilizationSignal:
    def __init__(self, config, exit_config):
        self.config = config
        self.exit_config = exit_config
        self.active = False
        self.episode_affected = False
        self.exit_multiplier = 1
        self.last_affected_exit = None
        self.clear_since = None
        self.last_sample = self.used_blocks = self.demand_blocks = None
        self._entry_samples = deque()
        self._clear_entry_window()
        self._reset_gamma()

    @property
    def raised(self):
        return self.gamma_steps > 0

    def _reset_gamma(self):
        self.gamma_steps = 0
        self.gamma_reference_blocks = None
        self.gamma_stopped = False
        self.last_gamma_trial = None
        self._clear_gamma_window()

    def _clear_gamma_window(self):
        self.raise_since = None
        self._gamma_previous = None
        self._gamma_block_seconds = 0.

    def _clear_entry_window(self):
        self.low_since = None
        self.entry_growth = None
        self._entry_samples.clear()

    def _entry_ready(self, now, capacity, eligible):
        if not eligible:
            self._clear_entry_window()
            return False

        window_s = self.config.confirmation_s
        self.low_since = self._since(self.low_since, now, True)
        samples = self._entry_samples
        samples.append((now, self.used_blocks))
        if now - self.low_since < window_s:
            return False
        # Keep the sample immediately before the rolling window boundary.
        while len(samples) > 2 and samples[1][0] <= now - window_s:
            samples.popleft()
        xs = [t - samples[0][0] for t, _ in samples]
        mean_t = fmean(xs)
        mean_blocks = fmean(blocks for _, blocks in samples)
        slope = sum((t - mean_t) * (blocks - mean_blocks)
                    for t, (_, blocks) in zip(xs, samples)) / sum((t - mean_t)**2 for t in xs)
        self.entry_growth = slope * window_s / capacity
        return self.entry_growth <= self.config.entry_growth_ratio

    @property
    def exit_confirmation_s(self):
        return self.exit_config.base_confirmation_s * self.exit_multiplier

    def end_episode(self, now):
        # A cause may clear while another guard keeps the same episode open.
        # Measure re-entry from the actual transition back to ordinary mode.
        self.last_affected_exit = now if self.episode_affected else None
        self.episode_affected = False
        self.clear_since = None
        self._clear_entry_window()
        self._reset_gamma()

    def observe(self, gate, now, *, enhanced, valid):
        cfg = self.config
        if not valid:
            self.clear_since = None
            self._clear_entry_window()
            self._clear_gamma_window()
            self.last_sample = None
            self.active = self.episode_affected
            return
        if self.last_sample is not None:
            gap = now - self.last_sample
            if gap < 0:
                raise ValueError('KV utilization clock moved backwards')
            if gap < cfg.sample_s:
                return
            # A replay fast-forward or an idle engine supplies no observations.
            if gap > 2 * cfg.sample_s:
                self.clear_since = None
                self._clear_entry_window()
                self._clear_gamma_window()
        self.last_sample = now
        capacity = gate.capacity_blocks
        # Active KV can exceed the Gate basis. Keep the original thresholds
        # relative to that basis, but validate against actual physical pages.
        cache = gate.scheduler.cache
        self.used_blocks = cache.capacity_blocks - cache.free_blocks
        if not 0 <= self.used_blocks <= cache.capacity_blocks:
            raise ValueError('physical KV occupancy outside usable pool')
        below_entry = self.used_blocks < cfg.entry_ratio * capacity
        below_target = self.used_blocks < cfg.target_ratio * capacity
        below_recovery = self.used_blocks < cfg.recovery_ratio * capacity
        assess_raise = enhanced and cfg.dynamic_gamma and not self.gamma_stopped
        self.demand_blocks = None
        sufficient = False
        if below_entry or (below_target and assess_raise) or (below_recovery and self.episode_affected):
            demand = gate._read_demand(include_pending_roots=True)
            self.demand_blocks = demand.blocks(demand.by_program)
            sufficient = self.demand_blocks >= cfg.demand_ratio * capacity

        if self.episode_affected:
            healthy = not below_recovery or not sufficient
            self.clear_since = self._since(self.clear_since, now, healthy)
            self.active = self.clear_since is None or now - self.clear_since < self.exit_confirmation_s
        elif self._entry_ready(now, capacity, below_entry and sufficient):
            if (not enhanced and self.exit_config.adaptive_confirmation
                    and self.last_affected_exit is not None
                    and now - self.last_affected_exit <= self.exit_config.short_reentry_s):
                self.exit_multiplier += 1
            self.active = self.episode_affected = True
            self.low_since = None
            self._entry_samples.clear()
        # 'enhanced' describes the mode before this observation. Ordinary-mode
        # evidence used for entry must never count toward the gamma step.
        eligible_cause = cfg.dynamic_gamma_all_causes or (self.episode_affected and self.active)
        if assess_raise and eligible_cause and (
                (below_target and sufficient) or (self.raised and not below_target)):
            self._observe_gamma_window(now, capacity)
        else:
            self._clear_gamma_window()

    def _observe_gamma_window(self, now, capacity):
        if self.raise_since is None:
            self.raise_since = now
            self._gamma_previous = (now, self.used_blocks)
            return

        duration = self.config.confirmation_s
        end = self.raise_since + duration
        previous_time, previous_blocks = self._gamma_previous
        self._gamma_block_seconds += previous_blocks * (min(now, end) - previous_time)
        self._gamma_previous = (now, self.used_blocks)
        if now < end:
            return

        mean_blocks = self._gamma_block_seconds / duration
        reference = self.gamma_reference_blocks
        old_step = self.gamma_steps
        if mean_blocks >= self.config.target_ratio * capacity:
            verdict = 'target_met'
        elif reference is not None and mean_blocks <= reference + 1e-9:
            verdict = 'no_increase'
        else:
            verdict = 'raise'
            self.gamma_steps += 1
            self.gamma_reference_blocks = mean_blocks
        self.gamma_stopped = verdict != 'raise'
        self.last_gamma_trial = dict(time_s=now, window_start_s=self.raise_since, window_end_s=end,
                                     capacity_blocks=capacity, mean_blocks=mean_blocks,
                                     reference_blocks=reference, step_before=old_step,
                                     step_after=self.gamma_steps, verdict=verdict)
        self._clear_gamma_window()

    @staticmethod
    def _since(previous, now, condition):
        if not condition:
            return None
        return now if previous is None else previous

    def status(self):
        return dict(sample_time_s=self.last_sample, used_blocks=self.used_blocks,
                    alive_demand_blocks=self.demand_blocks, active=self.active,
                    gamma_raised=self.raised, gamma_steps=self.gamma_steps,
                    gamma_stopped=self.gamma_stopped, low_since=self.low_since,
                    entry_growth_ratio=self.entry_growth,
                    clear_since=self.clear_since, raise_since=self.raise_since,
                    episode_affected=self.episode_affected, last_affected_exit_s=self.last_affected_exit,
                    exit_multiplier=self.exit_multiplier, exit_confirmation_s=self.exit_confirmation_s)
