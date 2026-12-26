# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU-only checks for the dedicated A3 launcher."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples import pace_a3 as launch


def test_config_only_runs_real_metadata_path_without_workers(monkeypatch, tmp_path, capsys):
    from pypto_serving.cli.main import main
    from tests.unit.model.deepseek_v41_a3.test_a3_runner import _v41_checkpoint_meta

    monkeypatch.delenv("TASK_DEVICE", raising=False)
    config = dict(_v41_checkpoint_meta(), model_type="deepseek_v41")
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    def check(cmd, **kwargs):
        assert cmd[-1] == "--check-config"
        assert main(cmd[4:]) == 0
        return SimpleNamespace(stdout=capsys.readouterr().out)

    monkeypatch.setattr(launch.subprocess, "run", check)
    monkeypatch.setattr(launch.subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected worker"))
    launch.main(["check", "--model", str(tmp_path), "--config-only", "--kv-offload-bytes", "1048576",
                 "--lazy-min-offload-tokens", "513", "--pace-diagnostics"])
    actual = json.loads(capsys.readouterr().out)
    assert actual["offload_bytes"] == 1048576 and actual["max_num_seqs"] == 16
    assert actual["groups"]["c1a"]["slots_per_partition"] == 4
    assert not actual["worker_started"]


def test_preflight_checks_shards_kernel_and_runtime_without_loading_weights(monkeypatch, tmp_path):
    (tmp_path / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "first", "q": "last"}}), encoding="utf-8")
    for name in ["quant_model_description.json", "first", "tokenizer.json", "optional/quarot.safetensors",
                 launch.KERNEL]:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text("placeholder", encoding="utf-8")
    env = {"PYPTO_LIB_ROOT": str(tmp_path)}
    with pytest.raises(FileNotFoundError, match="last"):
        launch.check_files(tmp_path, env)
    (tmp_path / "last").write_text("shard", encoding="utf-8")
    monkeypatch.setattr(launch, "find_spec", lambda m: None if m == "simpler" else True)
    with pytest.raises(RuntimeError, match="simpler"):
        launch.check_files(tmp_path, env)
    monkeypatch.setattr(launch, "find_spec", lambda m: True)
    launch.check_files(tmp_path, env)


@pytest.mark.parametrize("invalid", [
    ["smoke", "--devices", "0,1"], ["smoke", "--devices", ",".join(["1"] * 16)],
    ["smoke", "--config-only"], ["compare", "--timeout", "nan"], ["check", "--pace-max-stores", "1"],
])
def test_bad_run_rejected_before_start(invalid, tmp_path, monkeypatch):
    monkeypatch.delenv("TASK_DEVICE", raising=False)
    with pytest.raises(SystemExit):
        launch.arguments([*invalid, "--model", str(tmp_path)])


@pytest.mark.parametrize("failure", [None, "startup", "client"])
def test_compare_is_serial_private_and_always_cleans_up(failure, tmp_path, monkeypatch):
    # Replace the entire process boundary. Never launch a real device process.
    events = []
    folder = tmp_path / "results"
    monkeypatch.setenv("BENCH_ENGINE_TOKEN", "unused-existing-token")
    monkeypatch.delenv("TASK_DEVICE", raising=False)
    monkeypatch.setattr(launch, "sys", SimpleNamespace(platform="linux", executable="python"))
    monkeypatch.setattr(launch, "check_config", lambda cmd, env, p: {"policy": p})
    monkeypatch.setattr(launch, "check_files", lambda *args: None)
    monkeypatch.setattr(launch, "check_port", lambda port: None)
    monkeypatch.setattr(launch.secrets, "token_urlsafe", lambda n: "private-ephemeral-token")

    def start(cmd, *, env, start_new_session, **kwargs):
        policy = cmd[cmd.index("--scheduler-policy") + 1]
        assert start_new_session and "--check-config" not in cmd
        assert env.get("BENCH_ENGINE_TOKEN") == ("private-ephemeral-token" if policy == "pace" else None)
        events.append(("start", policy))
        return policy

    def wait(process, port, timeout):
        if failure == "startup":
            raise TimeoutError("startup")

    def client(cmd, *, env, **kwargs):
        policy = cmd[cmd.index("--policy") + 1]
        events.append(("client", policy))
        assert Path(cmd[1]).is_file()
        assert ("--snapshot" in cmd) == (policy == "pace")
        if failure == "client":
            raise RuntimeError("client")
        result = dict(errors=[], completed_programs=2, successful_calls=8, program_seconds={},
                      call_seconds={}, completion_tokens_per_s=1, delta={})
        Path(cmd[cmd.index("--output") + 1]).write_text(json.dumps(result), encoding="utf-8")

    monkeypatch.setattr(launch.subprocess, "Popen", start)
    monkeypatch.setattr(launch.subprocess, "run", client)
    monkeypatch.setattr(launch, "wait_for_service", wait)
    monkeypatch.setattr(launch, "stop_service", lambda p: events.append(("stop", p)))
    argv = ["compare", "--model", str(tmp_path), "--output-dir", str(folder), "--programs", "2"]
    if failure:
        with pytest.raises((RuntimeError, TimeoutError), match=failure):
            launch.main(argv)
        assert events[-1] == ("stop", "native")
        assert not (folder / "summary.json").exists()
    else:
        launch.main(argv)
        assert events == [(op, policy) for policy in ("native", "pace") for op in ("start", "client", "stop")]
        assert (folder / "summary.json").is_file()
    metadata = (folder / "launch.json").read_text(encoding="utf-8")
    assert "private-ephemeral-token" not in metadata and "unused-existing-token" not in metadata
