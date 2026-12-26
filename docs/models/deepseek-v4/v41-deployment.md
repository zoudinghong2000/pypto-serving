# DeepSeek V4.1 Flash Deployment

This page covers disaggregated deployment and single-node PACE scheduling for
DeepSeek V4.1 Flash. See [Prefill/decode disaggregation](../../user-guide/pd-disaggregation.md)
for the shared PD mechanism, configuration and lifecycle.

## DeepSeek V4.1 Flash on A3

Use an Ascend `W8A8_DYNAMIC` DeepSeek V4.1 checkpoint (I8 or BF16 Q-A/KV) with
Serving's `pypto-lib` submodule (`models/deepseek_v4_1_flash_w8a8`). Each
16-device PD node uses EP16 — symmetrically with TP4/DP4 on both nodes (shown
below), or asymmetrically with TP4/DP4 Prefill and `--tp 1 --dp 16` Decode — in
target-only mode or with DSpark K5
(`--speculative-config '{"method":"dspark","num_speculative_tokens":5}'`).
Configure [Mooncake](../../user-guide/pd-disaggregation.md#mooncake-on-a3)
(`"provider": "mooncake"`, default) or
[native HCCS](../../user-guide/pd-disaggregation.md#native-hccs-on-a3)
(`"provider": "hccs"`, native Fabric V2) on both hosts using a shared PD
configuration with one Prefill replica and one Decode replica; Mooncake
installation and RoCE setup are only required for the `mooncake` provider. On
each host, set `PD_ROLE` to its configured role and `PD_PORT` to the matching
port.

```bash
task-submit --device auto --device-num 16 --run \
  'pypto-serving --model "$MODEL_DIR" --platform a2a3 --devices "$TASK_DEVICE" \
     --tp 4 --dp 4 --ep 16 --pd-config "$PD_CONFIG" --pd-role "$PD_ROLE" \
     --host 0.0.0.0 --port "$PD_PORT" --max-model-len 8192 --max-num-seqs 16 \
     --max-num-batched-tokens 4096 --async-scheduling'
```

Export the variables used in the command before submitting the job. Each role
compiles only its own L3 phase (`l3_prefill_fwd` or `l3_decode_fwd`) through
PyPTO's persistent JIT cache (`PYPTO_CACHE=1` / `PYPTO_CACHE_DIR`), or you can
precompile on CPU via `python -m pypto_serving.model.deepseek_v41_a3.precompile`.
Start the Router with the same PD configuration.

Native cache pages hold 128 stored rows: 256 source tokens for C2A (`ratio=2`)
and 128 source tokens for C1A and SWA (`ratio=1`). Prefix reuse covers C2A and
C1A at 256-token alignment. On the final chunk, P hands off the rolling window,
recurrent state (`STATE_CAPACITY=8`), and private `draft_kv` (for DSpark K5)
over the native data plane; both providers share the same native cache layout.
The first token is carried in the control-plane handoff metadata
(`Plan.first_token`). Greedy and stochastic (`temperature`, `top_p`; default
`temperature: 1.0`, `top_p: 1.0`; `top_k` is rejected) requests read device
`sampled_ids` directly; host-only controls such as grammar constraints and
stop-token masks fall back to host logits. D rebuilds the request's Engram
history and continues decoding. Two-slot ping-pong async Decode pipelining is
used for target-only Decode and for DSpark K5 with TP1 and device-resident
Engram; symmetric TP4/DP4 Decode falls back to synchronous Decode when K5 is
enabled, even if `--async-scheduling` is passed. Use `--no-async-scheduling` on
both nodes for a synchronous run.

For V4.1 A3, Prefill replays the last 128 tokens of a nonempty prefix
hit to rebuild private sliding-window state. Hits and nonterminal chunks
end at 256-token C2A page boundaries. With an 8192-token budget, a hot
nonterminal first chunk processes 8064 rows, including the replay. This
is an approximate recovery of multi-layer state. It can change logits
relative to a cold prompt. Only the compressed history and index pages
are shared between requests. The Decode placement option
`pd.decode_prefix_balance` lets Decode trade at most one chunk of prefix
reuse for a less loaded partition at admission. It defaults to `false`.

Either A3 node can use its own [DDR history pool](../../user-guide/kv-cache-offload.md)
with prefix caching. With DDR enabled, Decode reserves the full prompt and
immediately starts loading missing prefix pages. Prefill can write the
disjoint suffix and final private state while the LOAD runs. Decode waits
for both completions before it adopts the request. With
`pd.decode_prefix_balance`, equal prefix and load scores favor the group
that needs fewer bytes restored from DDR. For equal restore sizes, Decode
prefers the group that can reuse more in-flight LOAD bytes.

To use the V4.1 A3 W8A8 fused target MoE, set
`PYPTO_V41_A3_FUSED_MOE=1` for both Decode precompilation (`--phase decode`)
and the dedicated Decode service. The default is `0`. The enabled graph
uses NZ routed weights and supports at most 64 owned rows per rank.
The DSpark drafter retains its own ND expert weights. Prefill and mixed
workers ignore this switch. Check the Decode startup log for
`fused_moe=True packed_routed_weights=True` before benchmarking.

### Experimental PACE scheduling for mixed A3 serving

PACE groups related requests into programs. It tracks how long each dependency
path has waited and uses that history, remaining prefill work and estimated KV
demand to choose which programs can run. The ordinary scheduler remains the
default. This adapter uses one engine and one scheduler for all local attention
partitions. It rejects separate Prefill or Decode roles, speculative decoding and
independent serving replicas. Start with TP4, DP4, EP16 and target-only decoding.

#### Test one dedicated A3 node

Use the [A3 runtime installation](../../get-started/installation.md), the
matching `pypto-lib` submodule and a local Ascend W8A8_DYNAMIC checkpoint.
Run from the checkout root in the prepared Python environment. The launcher
uses this checkout first and accepts a custom `PYPTO_LIB_ROOT`. With no
override it uses the bundled `pypto-lib`. Set `--devices` or `TASK_DEVICE` to
16 distinct comma-separated IDs. The fallback is 0 through 15.

```bash
export MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-W8A8
python examples/pace_a3.py check
```

The check parses the actual serving configuration, looks for the kernel,
checkpoint files and Python modules, and starts no workers. Use
`check --config-only` for a metadata-only check with just the model
`config.json` and serving configuration dependencies. Neither check tests
the driver, device availability, weight contents or physical memory capacity.
For mixed V4.1 A3, `--max-num-seqs 16` means four slots in each of four
partitions. The 4096-token step budget applies to each partition.

The next commands launch real workers and need exclusive use of the selected
devices. Use a fresh output directory for each run.

```bash
python examples/pace_a3.py smoke --output-dir smoke-01
python examples/pace_a3.py compare --programs 32 --concurrency 16 --prefix-words 2048 \
  --max-tokens 64 --timeout 600 --output-dir compare-01
```

The launcher binds to loopback, generates a temporary control credential,
waits for health, runs the client and stops its own process group. The
startup timeout defaults to 1800 seconds. Use `--startup-timeout` for
longer compilation. The smoke test uses the four-second root room.
The comparison runs fresh native and PACE servers sequentially, with
immediate release for both by default. Pass `--root-interval 4` to measure
PACE batching separately. The dedicated PACE server has no queue cap and
uses client-side request timeouts. Keep these settings local to tests.

Each program submits one root, two children and one join using fixed
dialogue histories. This makes inputs repeatable across schedulers. The
test checks valid responses and workflow dependencies. It does not evaluate
answer quality or reproduce an AgentX benchmark. A smoke pass has four
successful calls, one completed program and an empty `errors` array.
Check `launch.json`, each policy's log and JSON report, `controller.json`
and the final `summary.json`. The report gives end-to-end latency percentiles
and client completion tokens per elapsed second, including waiting time.
The histogram deltas under `ttft` and `tpot` are counts and sums.
Detailed diagnostics can contain program IDs. Keep artifacts local.

To exercise demand gating with a smaller logical budget, try a separate
pressure run. The limits below affect the controller and leave the physical
page allocator unchanged. Signal activation depends on sustained conditions.

```bash
python examples/pace_a3.py smoke --programs 64 --concurrency 32 --prefix-words 3072 \
  --max-tokens 128 --timeout 900 --root-interval 0 --kv-admission-budget-tokens 32768 \
  --pace-diagnostics --output-dir pressure-01
```

DDR is disabled by default. After sizing the
[host memory pool](../../user-guide/kv-cache-offload.md), add
`--kv-offload-bytes "$DDR_BYTES"` to a separate test. In a comparison both
servers use the same instance-wide physical budget. A successful run alone
does not imply that pages were evicted or restored. Inspect DDR bytes,
`restore_requests`, `restored_prefix_gain_tokens` and `lost_prefix_tokens`.
For independent client use on an idle dedicated server, run
`python examples/pace_a3_client.py --policy pace` with the same
`BENCH_ENGINE_TOKEN` as the server. This changes the instance-wide root
room until it is reconfigured or the server restarts.

#### Manual configuration and HTTP protocol

Check model metadata and CLI settings without starting workers or loading
weights. The example describes 16 logical devices. Actual page capacity becomes
available only after worker initialization.

```bash
pypto-serving --model "$MODEL_DIR" --platform a2a3 \
  --devices 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 --tp 4 --dp 4 --ep 16 \
  --max-model-len 8192 --max-num-seqs 16 --max-num-batched-tokens 4096 \
  --block-size 128 --enable-prefix-caching --enable-dplb --async-scheduling \
  --scheduler-policy pace --check-config
```

The controller starts lazily with worker-reported pool sizes. It estimates
history demand in 128-token C1A pages and deduplicates shared physical page IDs
across programs. Before placement, a shared prefix can look reusable for
more requests than its home partition can hold. The estimate is refreshed
as placement changes. The allocator checks the known input,
committed replay, local slots, window, C2A and C1A pages in the same partition.
Prefill and decode retain separate homogeneous turns. A hot partition with
no free slot or insufficient token budget gets one retry before cold
fallback. A deferral for a copy, alignment or a partition budget does not
reject a restore probe as a KV failure. Long prefills retain the native
chunk budget and alignment.

| Option | Default | Meaning |
| --- | --- | --- |
| `--scheduler-policy` | `native` | Select `pace` for the integrated scheduler. `SCHEDULER_POLICY` can supply the default. |
| `--max-queued-requests` | 64 | Cap waiting requests including unreleased roots. Zero removes the limit. |
| `--queue-timeout-s` | 0 | Deadline before first admission. Zero disables it. |
| `--execution-timeout-s` | 0 | Deadline from first dispatch, including later pauses. Zero disables it. Both deadlines are checked at scheduling boundaries. |
| `--kv-admission-budget-tokens` | 0 | Aggregate controller budget in multiples of 128 tokens. Zero uses reported C1A capacity. Physical limits always apply. |
| `--kv-offload-bytes` | 0 | Native shared DDR capacity in bytes. Enable prefix caching for this path. |
| `--pace-max-stores` | 0 | Upper bound on concurrent STORE pages. Zero keeps native batching. |
| `--lazy-min-offload-tokens` | 0 | Minimum complete aligned history to store in DDR. Short histories remain eligible for device reuse. Crossing the threshold includes the earlier pages. |
| `--lazy-min-restore-gain-tokens` | 0 | Minimum additional logical prefix coverage before starting a DDR restore. |
| `--pace-diagnostics` | off | Enable detailed observations for short experiments. Trace storage may grow with the run. |

Queue saturation returns HTTP 429. Queue and execution deadlines return
HTTP 504. After streaming headers have been sent, the stream carries the
same numeric error code in an error event followed by `[DONE]`.

Ordinary Chat and Completion requests have independent, automatically retired
programs. A workflow sends the following extra fields to `/v1/chat/completions`.

```json
{
  "messages": [{"role": "user", "content": "Plan one lookup."}],
  "job_id": "agent7",
  "this_func_call": "root",
  "parent_func_calls": [],
  "cache_salt": "r1:agent7"
}
```

Submit each child after all listed parents have succeeded. Use a unique
`this_func_call` and set `parent_func_calls` to the direct parent IDs. The
optional `last_func_call` and `is_last_step` fields carry annotations. Explicitly
terminate the program even if `is_last_step` is true. The portion of `cache_salt`
before the first colon is the run ID. The full salt and
`X-PyPTO-Cache-Namespace` scope both device and host cache keys. Treat these
client-provided values as cache routing hints. Deploy a trusted service
boundary for tenant authentication.

Configure `BENCH_ENGINE_TOKEN` privately on the server. These controls require
`Authorization: Bearer <token>` and are registered only for PACE.

| Method and path | Example body or result |
| --- | --- |
| `POST /internal/benchmark/root-room` | `{"programs":["r1:agent7"],"interval_s":4}` sets the release interval while drained. Use `{"programs":[],"interval_s":0}` for immediate release. |
| `POST /internal/benchmark/program-terminal` | `{"run_id":"r1","program_id":"agent7"}` retires workflow metadata after completion. |
| `POST /internal/benchmark/abort-run` | `{"run_id":"r1"}` cancels queued and active requests through the engine. |
| `GET /internal/benchmark/pace` | Controller state and source/configuration fingerprints. This may include program IDs. |

The default root release interval is four seconds for explicit workflows.
An ordinary request without workflow fields bypasses the room. For a
single-workflow latency check, set the interval to zero before submitting
requests. A root otherwise waits until the next release boundary, which
can add up to four seconds before the first token. Keep the same release
policy across comparable runs. The room retains the earliest batch for
each live program and drops the batch index at program termination.

For a controlled 64-client AgentX replay, add
`--max-queued-requests 0` to the PACE launch command or size the queue to
cover the largest expected burst, including unreleased roots and parallel
children. Zero disables queue backpressure. The default of 64 counts
waiting requests, not connected clients or running slots. Log HTTP 429
responses separately from model failures. Keep active slots, async mode,
prefix caching, DPLB and DDR budgets fixed for the comparison.

`/metrics/json` contains a `pace` object. `/metrics` contains `pypto_pace_*`
series. In particular, monitor the following during a replay.

- `max_partition_usage` is the largest fraction of C1A pages currently
  unavailable in one partition. Compare with `free_by_partition` across
  all three groups. The controller still uses an aggregate C1A budget.
- `restore_requested_prefix_tokens` counts logical coverage requested
  by readers. `restored_prefix_gain_tokens` counts extra coverage used at
  admission. `prefix_skipped_tokens` counts the positions actually skipped
  after subtracting window replay. `lost_prefix_tokens` includes completed
  restores that could not be used. Compare these with the native DDR trace
  and physical bytes. Readers can share copies within a partition. Spreading
  them across partitions can reduce recomputation at the cost of more copies.
- During homogeneous prefill, the decode speed signal charges elapsed time
  to active decoders delayed by that turn. The remaining-work estimate uses
  the per-request prefill chunk limit. If a resumed chunk contains window
  replay and new prompt tokens, only the new suffix advances the confirmed
  prefill position. These signals use scheduler feedback
  intervals, so measure client inter-token latency independently.
- The imported restore-cost high threshold of 40 compares logical restored
  tokens to generated tokens over a time window. Validate it against transfer
  timing, sustained pressure, throughput and latency on A3 before tuning.

On preemption the adapter retains committed IDs, optionally publishes complete
private history pages under request-specific keys, then frees native ownership.
After a hit, A3 rebuilds the last 128 tokens of the 256-token-aligned prefix
and processes the remaining suffix. Missing pages lead to recomputation.
Constrained generation and externally owned cache state remain protected.
The native worker preserves a seeded host sampler across a PACE pause. Hardware
numerics, transfer ordering and speed require independent device validation.

PathWait orders waiting requests and PACE selects programs for active
isolation. When a running request cannot grow its cache, passive preemption
protects earlier arrivals. Only later, recoverable requests in the same
partition are eligible. The newest eligible request with no outstanding
replies is preferred. If all eligible requests have outstanding replies,
the scheduler drains one and rechecks capacity before releasing any pages.
Equal arrival timestamps are ordered at ingress. Root-room release and
restarts preserve that order.

The CPU suite uses synthetic worker responses and copy completions. It
also replays reference policy decisions for PathWait, restore cost,
utilization, dynamic gamma and adaptive exit.

```bash
python -m pytest -q tests/unit/serving/sched/test_pace_*.py tests/unit/serving/server/test_pace_*.py
```

## DeepSeek V4.1 Flash on Ascend A5

Use separate Prefill and Decode hosts in the same SuperPoD and set
`"provider": "fabric_v2"` in the shared PD configuration. Each instance
uses TP1 with matching DP and EP sizes of 4 or 8. Both greedy and
stochastic (`temperature`, `top_p`) sampling are supported on device
(default `temperature: 1.0`, `top_p: 1.0`; `top_k` is rejected). Use the
same speculative configuration on both nodes.

Compute ranks own the exportable Fabric V2 pools. A data process on each
Prefill device imports both windows into its ACL context and issues
synchronous device-to-device copies in slices of up to 512 KiB.
Prefill can schedule further chunks while the data process copies.
Decode starts after native completion of the final chunk and state commit.

Build the Fabric mapping and copy helper on each host before allocating devices.
Use matching A5 CANN, PyPTO, Simpler and PTOAS builds with the V4.1
[Engram ABI](https://github.com/hw-native-sys/pypto/pull/3582) and
[Indexer support](https://github.com/hw-native-sys/pypto/pull/3611).
PD also needs the per-rank service hooks proposed in [PyPTO #3545](https://github.com/hw-native-sys/pypto/pull/3545)
and [Simpler #3231](https://github.com/hw-native-sys/simpler/pull/3231).
The compute rank must also allocate and release its own exportable Fabric V2
cache. [Simpler #3104](https://github.com/hw-native-sys/simpler/issues/3104)
tracks the A5 VMM allocation lifecycle.

The stock A5 CI pins lack these hooks and are not directly compatible with
`examples/a5_pd/prepare_sdk_overlay.py`. The overlay expects Simpler's chip
service code from [Simpler #3231](https://github.com/hw-native-sys/simpler/pull/3231)
paired with a compatible PyPTO revision whose `distributed_runner.py` matches
its patch points; it patches a private SDK copy and stops immediately if the
source layout differs.

```bash
export PYPTO_A5_PD_FABRIC_BUILD="$PWD/build/a5-fabric"
python examples/a5_pd/prepare_fabric.py "$PYPTO_A5_PD_FABRIC_BUILD"
python examples/a5_pd/prepare_sdk_overlay.py "$PWD/build/a5-fabric-sdk"
export PYTHONPATH="$PWD/build/a5-fabric-sdk${PYTHONPATH:+:$PYTHONPATH}"
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export HCCL_NPU_SOCKET_PORT_RANGE=auto
```

`pd-a5.json` declares one Prefill and one Decode replica and selects the
Fabric V2 provider. Replace the example addresses with the two hosts and keep
each port equal to the `--port` its node is started with.

```json
{
  "replicas": [
    {"host": "192.0.2.10", "port": 8000, "role": "prefill"},
    {"host": "192.0.2.20", "port": 8000, "role": "decode"}
  ],
  "pd": {"provider": "fabric_v2"}
}
```

Without `pd.provider`, the configuration defaults to Mooncake and V4.1 A5 PD
refuses to start.

Start Prefill with four assigned devices.

```bash
pypto-serving \
  --model /path/to/deepseek-v4.1-flash --served-model-name dsv41 \
  --backend npu --platform a5 --devices 0,1,2,3 \
  --dp 4 --tp 1 --ep 4 --block-size 128 --max-num-seqs 8 \
  --max-model-len 8320 --max-num-batched-tokens 4096 \
  --enable-chunked-prefill --no-enable-prefix-caching \
  --pd-config pd-a5.json --pd-role prefill --host 0.0.0.0 --port 8000
```

On the Decode host, use `--pd-role decode` and its configured port. For eight
devices, use `--dp 8 --ep 8` and the assigned devices. Start the Router with the
same file. After draining, stop the Router, Prefill, then Decode.

The example runs with prefix caching disabled. To use DDR on either model node,
replace `--no-enable-prefix-caching` with `--enable-prefix-caching` and set a
positive `--kv-offload-bytes` budget. To extend either node's cache to SSD, follow
the [cache offload guide](../../user-guide/kv-cache-offload.md#local-ssd-tier-for-a5-v41).

For DSpark speculative decoding, add
`--speculative-config '{"method":"dspark","num_speculative_tokens":3}'`
to both model commands. A5 supports draft widths from K1 through K7 (`1` to `7`);
P and D must use the same speculative configuration. Prefill sends the private
draft window in the final transfer. Decode initializes its local draft state
after the received cache is confirmed, then continues with its regular proposal
and verification steps.
