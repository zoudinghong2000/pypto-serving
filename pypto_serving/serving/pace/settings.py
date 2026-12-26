# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Immutable instance configuration and installed native policy provenance."""
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path

from .policy.pathwait_a24_gate import PathWaitA24Config
from .policy.restore_cost_window import RestoreCostConfig
from .policy.kv_utilization import KVUtilizationConfig
from .policy.prefill_speed_signal import PrefillSpeedConfig
from .policy.v3_exit import AdaptiveExitConfig
from .policy.prefill_return_predictor import PrefillReturnConfig

_PROFILE = json.loads((Path(__file__).parent / 'profile.json').read_text())


@dataclass(frozen=True)
class PaceConfig:
    pathwait: PathWaitA24Config = field(default_factory=lambda: PathWaitA24Config(**_PROFILE['pathwait']))
    restore_cost: RestoreCostConfig = field(default_factory=lambda: RestoreCostConfig(**_PROFILE['restore_cost']))
    kv_util: KVUtilizationConfig = field(default_factory=lambda: KVUtilizationConfig(**_PROFILE['kv_util']))
    prefill_speed: PrefillSpeedConfig = field(default_factory=lambda: PrefillSpeedConfig(**_PROFILE['prefill_speed']))
    exit_guard: AdaptiveExitConfig = field(default_factory=lambda: AdaptiveExitConfig(**_PROFILE['exit_guard']))
    return_predictor: PrefillReturnConfig = field(default_factory=lambda: PrefillReturnConfig(**_PROFILE['return_predictor']))
    max_inflight_per_program: int = _PROFILE['max_inflight_per_program']
    root_deadline_s: float = _PROFILE['root_deadline_s']
    root_waiting_room_s: float = _PROFILE['root_waiting_room_s']
    late_sort_s: float = _PROFILE['late_sort_s']
    diagnostics: bool = False
    selection_trace: bool = False
    running_kv_observe: bool = False
    root_service_order: bool = True
    batch_priority: bool = True
    batch_restore: bool = True
    liveness_floor: bool = True

    def __post_init__(self):
        for name in ('diagnostics', 'selection_trace', 'running_kv_observe', 'root_service_order',
                     'batch_priority', 'batch_restore', 'liveness_floor'):
            if type(getattr(self, name)) is not bool:
                raise ValueError(name + ' must be bool')
        if type(self.max_inflight_per_program) is not int or self.max_inflight_per_program <= 0:
            raise ValueError('max_inflight_per_program must be positive')
        for name in ('root_deadline_s', 'root_waiting_room_s', 'late_sort_s'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(name + ' must be finite and nonnegative')
        if self.pathwait.mode != 'ratio_isolate_forced':
            raise ValueError('Native PACE requires ratio_isolate_forced')


def policy_identity(config, *, host_cache=False):
    root = Path(__file__).parent
    files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in {'.py', '.json'}}
    identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    values = asdict(config)
    config_hash = hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
    return dict(runtime_sha256=identity, source_sha256=files, gamma_profile='dynamic',
        configuration=values, configuration_sha256=config_hash,
        variant='v41-a3-grouped-ddr-replay-v1' if host_cache else 'v41-a3-replay-v1', native_policy_package=True,
        cpu_kv_recovery=host_cache, decode_recompute=True, cpu_restore_cost_trigger=host_cache)
