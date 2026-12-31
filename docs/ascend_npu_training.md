# Ascend NPU support for nanotron

> **Scope**: an **opt-in** Ascend NPU backend (`NANOTRON_DEVICE=npu`) for single-machine
> single-card / two-card training (world size <= 2) and KV-cache-free text generation
> (`use_cache=False`; batch=1 via `--max-micro-batch-size 1`).
> **Verified platform**: Ascend 910B3 (A2) only — CANN 9.2.0, `torch==2.14.0+cpu`,
> `torch_npu==2.14.0`, `triton_ascend==3.2.1`, Python 3.12.15 (aarch64 / cp312).
> **Not verified**: CUDA hardware, Ascend A3 / A5 and other chips, multi-node, single-machine
> world size > 2 (WARNING only), Qwen2-MoE EP>1, KV-cache / ring attention, FP8, eval,
> Mamba / LLaMoE, SFT end-to-end. Statuses below are **smoke scale**, not production or
> numerical-equivalence claims.

## 1. Status and scope

* Opt-in only: processes without `NANOTRON_DEVICE=npu` (including `NANOTRON_DEVICE=cuda` and
  unset) keep upstream behaviour.
* No CUDA-related code was changed; CUDA-side claims are **static proofs only** — there is no
  GPU host in this environment, so CUDA runtime is not verified.
* `verified` means smoke-scale evidence (tiny / 30-step runs or real-weight qualitative smoke),
  not production-scale convergence or numerical equivalence.

## 2. Activation and launch

Set `NANOTRON_DEVICE=npu` explicitly. Five sanctioned activation points exist:

1. the top-of-file hook in `run_train.py` (recommended entry);
2. the top-of-file hook in `run_generate.py` (recommended generation entry);
3. the compatible wrappers `python -m nanotron.npu.entry` / `python -m nanotron.npu.generate_entry`;
4. `tests_npu/conftest.py` (`-m npu` / `require_npu`, lazy — never at collection time);
5. an out-of-repo driver or an ad-hoc `bootstrap.install()` call.

`run_train.py` and `run_generate.py` check `NANOTRON_DEVICE` inline before importing
nanotron/torch; without the opt-in they behave exactly like upstream.

### 2.1 Launch commands

```shell
export NANOTRON_DEVICE=npu
export NANOTRON_NPU_CKPT_ROOT=<out-of-repo checkpoint root>
export ASCEND_HOME_PATH=<CANN install directory>
export PYTHONPATH=<4 CANN entries derived from ASCEND_HOME_PATH, see section 3>
export LD_LIBRARY_PATH=<4 CANN/driver directories derived from ASCEND_HOME_PATH, see section 3>
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Training (single card)
ASCEND_RT_VISIBLE_DEVICES=<free card id> \
  <venv>/bin/torchrun --nproc_per_node=1 --master-addr 127.0.0.1 --master-port <free port> \
  run_train.py --config-file examples/npu/v1_llama.yaml

# Training (two cards, e.g. data parallel)
ASCEND_RT_VISIBLE_DEVICES=<two free card ids> \
  <venv>/bin/torchrun --nproc_per_node=2 --master-addr 127.0.0.1 --master-port <free port> \
  run_train.py --config-file examples/npu/two_card_llama_dp2.yaml

# Generation (no KV cache, greedy; batch=1 requires --max-micro-batch-size 1)
ASCEND_RT_VISIBLE_DEVICES=<free card id> \
  <venv>/bin/torchrun --nproc_per_node=1 --master-addr 127.0.0.1 --master-port <free port> \
  run_generate.py --ckpt-path <out-of-repo checkpoint> --max-new-tokens 32 --max-micro-batch-size 1

# Optional in-repo launchers
NANOTRON_NPU_PYTHON=<venv>/bin/python bash examples/npu/run_config.sh examples/npu/v1_llama.yaml
NANOTRON_NPU_PYTHON=<venv>/bin/python NANOTRON_NPU_WEIGHTS_DIR=<weights-dir> bash examples/npu/r1_smollm2_real.sh
```

`--nproc_per_node` must equal the YAML world size `dp * tp * pp * cp * ep` (for
`two_card_llama_dp2.yaml` that is `2`). The in-repo launchers derive the process count from
the YAML and fail fast on a mismatch.

Training NPU-only flags (`nanotron.npu.entry` parses and strips them; `run_train.py`'s
argparse does not recognize them):

* `--checkpoints-path <abs path>` overrides `checkpoints.checkpoints_path`;
* `--resume-from <run>/<step>` overrides `checkpoints.resume_checkpoint_path` to
  `<checkpoints-path-or-yaml-value>/<run>/<step>`;
* `${NANOTRON_NPU_CKPT_ROOT}` in a config still has to be exported before launch — the
  placeholder in the YAML is expanded before the flag override is applied;
* `--checkpoints-path` must be an absolute path; rendered-config and coverage outputs are
  refused inside the repository (the entry checks them). The disk-CLM launcher additionally
  refuses checkpoint / corpus / log roots inside the repository.

The disk-CLM launcher (`examples/npu/r1_smollm2_real.sh`) requires `NANOTRON_NPU_WEIGHTS_DIR`
to contain a `SmolLM2-135M/` directory (the YAML's `tokenizer_name_or_path`).

Generation flags:

| Flag | Default | Meaning |
|---|---|---|
| `--ckpt-path` | required | Checkpoint directory (must contain `config.yaml`). |
| `--max-new-tokens` | `128` | Maximum number of new tokens to generate. |
| `--dp` / `--pp` / `--tp` | `1` / `0` / `0` | Parallel sizes; `--pp`/`--tp` default `0` and a `0` value is inferred from the checkpoint config (`--dp` defaults to `1`). |
| `--use-cache` | off | Not supported on NPU: `use_cache=True` raises `NotImplementedError` in `decode.py`. |
| `--max-micro-batch-size 1` | unset | NPU-only flag (stripped by `generate_entry`), required for batch=1; equivalent to `NANOTRON_NPU_GEN_MAX_MICRO_BATCH_SIZE=1`. |

Key training config fields (see `examples/npu/v1_llama.yaml` and the config table in
`examples/npu/README.md`):

| Field | Meaning |
|---|---|
| `parallelism.dp` / `tp` / `pp` / `context_parallel_size` / `expert_parallel_size` | Parallel sizes; world size = product (must equal `--nproc_per_node`). |
| `parallelism.tp_mode` / `tp_linear_async_communication` | Tensor-parallel mode (`ALL_REDUCE` in verified configs) and async TP (`false` in verified configs). |
| `model.dtype` / `model.model_config.*` | Parameter dtype (`bfloat16` in verified configs) and model hyper-parameters (layers, hidden size, heads, `tie_word_embeddings`, ...). |
| `optimizer.optimizer_factory` / `learning_rate_scheduler` | Optimizer (AdamW; `torch_adam_is_fused: true` in verified configs) and LR schedule. |
| `optimizer.zero_stage` / `accumulate_grad_in_fp32` | ZeRO stage (`0` in verified configs) and fp32 gradient accumulation (`true` in verified configs). |
| `data_stages[].data.dataset` | Data source: `null` = dummy infinite data generator; a dataset path selects disk CLM data. |
| `tokenizer.tokenizer_name_or_path` | Tokenizer id or local path; must resolve offline and match `vocab_size`. |
| `general.seed` | Random seed. |
| `tokens.micro_batch_size` / `sequence_length` / `train_steps` | Batch and step sizes. |
| `checkpoints.checkpoint_interval` / `resume_checkpoint_path` | Save interval and resume checkpoint (overridable with `--resume-from`). |

### 2.2 Card / node guard

`bootstrap.require_single_card()` runs before `bootstrap.install()`:

* single-machine world size 1 or 2: pass silently (supported);
* single-machine world size > 2: log a WARNING (UNTESTED) and continue;
* multi-node / unknown layout (`WORLD_SIZE > 1` and `LOCAL_WORLD_SIZE` is unset or
  `LOCAL_WORLD_SIZE < WORLD_SIZE`): fail fast with `NpuMultiCardUnsupported` unless
  `NANOTRON_NPU_ALLOW_MULTI_CARD=1` (escape hatch, unverified).

## 3. Environment and installation

### 3.1 Prerequisites and setup

* Architecture / ABI: **aarch64**, **cp312**, **Python 3.12.15** (the tested venv).
* **CANN toolkit 9.2.0** + matching driver (set `ASCEND_HOME_PATH`; optional
  `ASCEND_DRIVER_HOME` defaults to `<parent of ASCEND_HOME_PATH>/driver`).
* An **offline wheelhouse** (`WH`) containing the 73 pinned distributions in
  `examples/npu/requirements-npu.txt` (including `torch-2.14.0+cpu` and `torch_npu-2.14.0`)
  plus the separate `triton_ascend-3.2.1` wheel (74 wheels in total).
* `pyproject.toml` is unchanged; the NPU path uses a separate venv + pinned requirements file
  instead of the upstream `uv` / extras route.

```shell
export VENV=<new venv directory>
export WH=<wheelhouse directory>
export ASCEND_HOME_PATH=<CANN install directory>
bash examples/npu/setup_env.sh
```

`setup_env.sh` fails fast on missing `VENV` / `WH` / `ASCEND_HOME_PATH`, creates a fresh venv
(`NANOTRON_NPU_ALLOW_EXISTING_VENV=1` allows a non-empty one with a WARNING), installs
`torch==2.14.0+cpu`, `torch_npu==2.14.0`, `examples/npu/requirements-npu.txt` (73 pins),
`triton_ascend==3.2.1 --no-deps`, and `pip install --no-deps --no-build-isolation -e .`, then
runs `examples/npu/selfcheck_env.py`. It never installs or uninstalls a separate `triton`
distribution. `pip check` may report unsatisfied host CANN system packages
(e.g. `cannsim`, `ms-service-profiler`) — that is expected and not an install failure.

The NPU runtime venv (73 pins in `requirements-npu.txt`) does **not** contain `pre-commit`
or `pylint`: they are development tools and are kept out of the runtime pin list so the
runtime venv self-check count stays at 73 pins. Install them separately from the mirror /
wheelhouse via `examples/npu/requirements-npu-dev.txt` (or
`pip install pre-commit pylint` from the mirror/wheelhouse). Running `pre-commit` offline
needs the hook repository cache (`~/.cache/pre-commit`) or network access.

### 3.2 Wheelhouse acquisition

```shell
mkdir -p "$WH"
python3 -m pip download --dest "$WH" --only-binary=:all: \
  -r examples/npu/requirements-npu.txt \
  --extra-index-url <torch-cpu-index-url> --extra-index-url <ascend-wheel-index-url>
# triton_ascend is not an install line in requirements-npu.txt; download it explicitly:
python3 -m pip download --dest "$WH" --only-binary=:all: --no-deps \
  triton_ascend==3.2.1 --extra-index-url <ascend-wheel-index-url>
# torch-2.14.0+cpu and torch_npu-2.14.0 come from the indexes above (or copy them into $WH).
ls "$WH" | wc -l   # should be >= 74 wheel files (73 pins + triton_ascend)
python3 -m pip install --dry-run --no-index --find-links "$WH" --ignore-installed \
  -r examples/npu/requirements-npu.txt
```

The exact index URLs depend on your PyTorch / Ascend mirror; the two placeholders above are
intentional. `setup_env.sh` verifies offline resolvability before creating the venv.

The `pip download` commands above are examples, not part of the recorded verification; no
wheel checksums are shipped with the repository. To verify a wheelhouse yourself, generate a
manifest (e.g. `sha256sum "$WH"/*.whl > "$WH/SHA256SUMS"`) and compare it on each machine. The
recorded clean-venv rebuild used an existing 74-wheel wheelhouse and installed offline
(`--no-index`), matching the 73 pins in `requirements-npu.txt`.

### 3.3 CANN environment (4 + 4 entries)

`setup_env.sh` derives and exports:

* `PYTHONPATH` (4 entries, replaces any inherited value):
  `<ASCEND_HOME_PATH>/python/site-packages`,
  `<ASCEND_HOME_PATH>/opp/built-in/op_impl/ai_core/tbe`,
  `<parent>/ascend-toolkit/latest/python/site-packages`,
  `<parent>/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe`.
* `LD_LIBRARY_PATH` (4 directories, prepended and de-duplicated):
  `<ASCEND_HOME_PATH>/lib64`, `<ASCEND_DRIVER_HOME>/lib64`,
  `<ASCEND_DRIVER_HOME>/lib64/common`, `<ASCEND_DRIVER_HOME>/lib64/driver`.

Both can be overridden verbatim with `NANOTRON_NPU_CANN_PYTHONPATH` /
`NANOTRON_NPU_LD_LIBRARY_PATH`.

### 3.4 Version table (measured in the verified venv)

| Component | Version |
|---|---|
| Python | `3.12.15` |
| PyTorch | `2.14.0+cpu` |
| `torch_npu` | `2.14.0` |
| `triton` (on-disk module version) | `3.2.0` |
| `triton_ascend` | `3.2.1` |
| `transformers` | `5.12.0` |
| `einops` | `0.8.2` |
| `psutil` | `6.0.0` |
| `pyarrow` | `15.0.2` |

The `triton` module is shipped by `triton_ascend==3.2.1`: its `RECORD` has a single owner
(`triton_ascend-3.2.1.dist-info` only). Do not install or uninstall a separate `triton`
distribution — both distributions would share `site-packages/triton/**` files.

### 3.5 Why `--no-deps`

`pyproject.toml` is unchanged (upstream dependency list); the NPU path installs the pinned
closure from `requirements-npu.txt` and then `pip install --no-deps --no-build-isolation -e .`
so that pip does not pull unpinned/upstream extras.

## 4. Training, resume and fallback

Training configs and launchers live in `examples/npu/` (**27 YAML configs**, **7 shell
scripts**, **4 Python files**, 1 runtime requirements file plus
`requirements-npu-dev.txt` for development tools). See `examples/npu/README.md` for the full
config table.

* Data: dummy generator and disk CLM data (the disk-CLM launcher uses a deterministic
  synthetic corpus and randomly initialised weights — path verification, not model quality).
* Optimizer / LR scheduler: AdamW (including fused NPU path); verified configs use `bf16`
  with `accumulate_grad_in_fp32: true` and `zero_stage: 0`. **Hard constraint**: with `bf16`
  parameters and `torch_adam_is_fused: true`, `accumulate_grad_in_fp32: true` is mandatory;
  otherwise `NpuFusedAdamW` raises `TypeError` (its parameters must be float32 or float16).
* Checkpoint save / load and resume: `tests_npu/tools/compare_c15.py --mode resume` compares
  a resumed run against the continuous run; `--mode determinism` labels a same-seed rerun.
* Tied weights: 2-card pp=2 determinism test plus `tie_word_embeddings: true` configs;
  the cross-implementation bound is `MAX_CROSS_IMPL_ULP = 8` (observed at most 1 ULP).
* Registry size: **84 registry entries = 68 patches + 16 shims**; the **16 shims** cover
  **3 module families** (`flash_attn`, `triton`, `grouped_gemm`).
* Fused kernels default to `strict` mode: any unsupported shape records a fallback event and
  raises `FusedKernelFallbackError`. `NANOTRON_NPU_FUSED_FALLBACK=record` is the escape hatch
  (`record` is not the default).

### 4.1 Default-escalating fallback call sites

Every `record_fallback(...)` call that does not pass an explicit `escalate=` decision escalates
under the default `strict` mode and must be listed here:

| File | reason | Trigger |
|---|---|---|
| `src/nanotron/npu/kernels/rotary.py` | `fused kernel raised` | `torch_npu.npu_rotary_mul` raises `RuntimeError` |
| `src/nanotron/npu/kernels/rotary.py` | `fused precondition not met` | `fused_rotary_supported(...)` is false |
| `src/nanotron/npu/kernels/attention.py` | `fused kernel raised` | `torch_npu.npu_fusion_attention` raises any exception in `_call_fused` |
| `src/nanotron/npu/kernels/layer_norm.py` | `fused precondition not met` | `is_rms_norm=True` and `fused_rms_norm_supported(...)` is false |
| `src/nanotron/npu/kernels/moe_grouped.py` | `fused kernel raised` | `gmm` `_NpuGroupedMatmul.apply` raises any exception |
| `src/nanotron/npu/kernels/moe_grouped.py` | `fused precondition not met` | `grouped_matmul_supported(...)` is false |
| `src/nanotron/npu/patches/_torch_proxy.py` | `torch_npu.optim.NpuFusedAdamW is unavailable on this host` | `fused=True` inside the window but `resolve_npu_fused_adamw()` returns `None` |
| `src/nanotron/npu/patches/_torch_proxy.py` | `could not bind arguments to inspect fused kwargs` | `fused=True` and argument binding fails (signature unavailable or `bind` raises `TypeError`) |
| `src/nanotron/npu/patches/_torch_proxy.py` | `NpuFusedAdamW does not implement` | `fused=True` and an unsupported kwarg is requested |
| `src/nanotron/npu/patches/logging_.py` | `torch_npu is not importable, the torch_npu version line was skipped` | `import_torch_npu()` returns `None` while appending the torch_npu version line |

### 4.2 Resume evidence note

The first Qwen2 single-card resume artifact in the strict evidence batch is **invalid**: its
config pointed to a non-existent step-10 checkpoint, so it ran from scratch and only proves
same-seed determinism.

A valid Qwen2 single-card resume was re-verified later (including on the final tree): a
continuous 30-step run with `checkpoint_interval=10`, then resume from step 10
(`start_iteration_step: 10`), `compare_c15.py --mode resume` exit 0, with weights /
optimizer / lr_scheduler / rng / metadata all `True`.

Llama single-card, Llama TP2 and Qwen2-MoE resume passed on commit `7bc51003`. The disk-CLM
resume `compare_c15.py` exits 3 because only `random.global_state.torch_cpu` differs; weights
/ optimizer / lr / metadata are equal at tensor level.

### 4.3 Performance

Single observation from one **non-exclusive** run (not exclusive, not a formal benchmark, no
GPU baseline; tiny / smoke-scale configs): the single-card Llama baseline config (30 steps)
**26.5 ms/step, 19.3K tok/s, 468.32 MiB allocated / 564 MiB reserved**; the disk-CLM run
(200 steps) **478.0 ms/step, 8.57K tok/s, 4419.52 MiB allocated / 4794 MiB reserved**.

### 4.4 `position_ids` vs `None` branch difference

Generation threads `position_ids` through the rotary path; the `position_ids=None`
training branch uses the fused rotary kernel. The two branches are not bitwise equal:
measured on an earlier commit, a 30-layer generation logits comparison showed
`max_abs_diff = 0.03125` (= 1 bf16 ULP; `0.0625` with padding). The training path never
takes the `position_ids` branch (`position_ids_branch_hits = {}`).

### 4.5 Developer note: REPL fingerprints

Every REPL patch pins an `upstream_fingerprint` (whole-file blob + target-function AST hash)
in `src/nanotron/npu/registry.py`. In particular, three of them target shared whitelist
files — `src/nanotron/serialize/optimizer.py`, `src/nanotron/helpers.py` and
`src/nanotron/data/dataloader.py`.

Only an **AST mismatch** of the target function fails fast (`repl-fingerprint-match`). A
whole-file **blob** change whose target-function AST still matches is reported as a
`WARNING` and passes (unrelated edits elsewhere in the same file are not semantic drift).
Still review and refresh the pinned fingerprint when rebasing upstream, because any AST
drift is a hard failure.

### 4.6 Running the NPU test suite

```shell
# CPU-only host (no torch_npu / CANN needed):
cd <repo> && unset PYTEST_ADDOPTS && python -m pytest tests_npu/ -m cpu

# NPU host:
NANOTRON_DEVICE=npu python -m pytest tests_npu/ -m npu
```

* `tests_npu/pytest.ini` fixes `-n 0` (serial; upstream `tests/pytest.ini` uses `-n 35`).
* Only two markers are registered: `cpu` and `npu`.
* `tests_npu/` is not collected by upstream CI (`pytest tests/`); run it manually.
* The two-card test (`test_tied_weights_determinism.py`) needs 2 visible cards and may
  require `HCCL_NPU_SOCKET_PORT_RANGE` (the `-m npu` session fixture derives one when it is
  unset).
* A bare `pytest` invocation at the repository root is guarded by `tests_npu/conftest.py`
  (no `tests_npu` collection, no sys.path pollution).

## 5. Platform gate

`src/nanotron/npu/platform.py` probes `(device_name, cann_version, torch_npu_version)` and
runs **before** the first shim / patch:

* device name must be exactly `Ascend910B3`;
* CANN / `torch_npu` must be the **same major** as the verified versions, a **stable** release
  (pre-release rc/alpha/beta/dev/pre refused), and `>=` the verified versions — compatible
  non-exact triples pass with a WARNING; the exact verified triple passes silently;
* **cross-major**, **pre-release**, older, unparsable or `UNKNOWN` triples and other chips are
  refused (`NpuBootstrapError`) unless `NANOTRON_NPU_ALLOW_UNKNOWN_CHIP=1` is set (escape
  hatch, unverified).

Only `Ascend910B3` / CANN 9.2.0 / `torch_npu` 2.14.0 is measured; other compatible versions
are allowed with a WARNING but unverified. Determinism configuration runs before the platform
gate, so an unsupported platform may already have the process-level determinism switch set
before the refusal.

## 6. Model and feature matrix (single source of truth)

Status vocabulary (only these five):

| Status | Meaning |
|---|---|
| `verified` | real execution evidence exists (smoke scale, see notes) |
| `supported-but-unverified` | code path exists but has no real execution evidence (including skipped tests) |
| `unsupported-declared` | explicitly refused (`NotImplementedError` / disabled registry entry / recorded skip), never silent |
| `blocked-by-upstream-public-bug` | blocked by an upstream device-agnostic defect in shared files |
| `not-restored-by-scope` | deliberately out of scope |

> **Evidence note**: the training / generation results in this matrix were collected on
> commit `7bc51003`. Later commits (`b15a1cde`, `8fdb2987`, `b4c7f886`, `ec8f942d`) changed
> only bootstrap retry / error / fallback paths, tests and documentation; the final tree was
> verified by the CPU / NPU pytest suites, docs-facts, pre-commit and a Qwen2 single-card
> resume re-run. The full training matrix was not rerun on the final tree (see section 4.2).

| Item | Status | Notes |
|---|---|---|
| Llama (single-card, DP2, TP2, PP2) | `verified` | 30-step smoke runs; two-card configs `two_card_llama_{dp2,tp2,pp2}.yaml`. |
| Qwen2 dense (single-card, TP2, DP2) | `verified` | flash-attention-2 varlen kv-packed path; dense document masking explicitly unsupported. |
| Qwen2-MoE (EP=1; single, DP2, TP2, PP2) | `verified` | Limited to `enable_shared_expert=false`; EP>1 is `blocked-by-upstream-public-bug` (`Qwen2MoELayer` has no expert-parallel communication). |
| StarCoder2 (single MQA; DP2/TP2 GQA) | `verified` | MQA+DDP is `blocked-by-upstream-public-bug`; two-card configs use GQA. StarCoder2 generation is `supported-but-unverified`. |
| SmolLM2-135M (disk-CLM training + real-weight generation) | `verified` | The disk-CLM run uses randomly initialised weights and a deterministic synthetic corpus; generation is a qualitative smoke. |
| Tied weights | `verified` | Verified by the 2-card pp=2 `clip_grad_norm` determinism test (`test_tied_weights_determinism.py`, 16 passed); the tie-on / tie-off configs only ran 3 steps in an earlier historical batch and were not rerun in the final batch. |
| Checkpoint save / load / resume | `verified` | Save on all final configs; resume verified on Llama single, Llama TP2, Qwen2-MoE on `7bc51003`; Qwen2 single-card resume re-verified on the final tree (see 4.2); one early Qwen2 resume artifact was invalid (see 4.2); disk-CLM resume `compare_c15.py` exits 3 because only `random.global_state.torch_cpu` differs. |
| Text generation (batch=1, no KV cache, greedy) | `verified` | Real SmolLM2-135M output is not garbled but wrong/repetitive (qualitative smoke); default batch=2 remains scrambled (upstream `decode.py:314` axis bug). `--max-micro-batch-size 1` is required; the decode wrapper (`nanotron.generation.decode.decode_text`) is applied only when `NANOTRON_NPU_GEN_MAX_MICRO_BATCH_SIZE` is set. |
| Fused kernels + strict fallback | `verified` | Unit tests (attention / RMSNorm / MoE gmm / fused AdamW); default `strict`, `record` is the escape hatch. |
| Platform gate | `verified` | Unit tests + exact triple on host. |
| Opt-in / card guards | `verified` | Unit tests + guard runs (world>2 WARNING, multi-node refused). |
| `position_ids` chain | `verified` | Unit tests + generation logs; training branch hits = 0. |
| SFT end-to-end | `supported-but-unverified` | CLM only was executed. |
| Long sequences (4096 / 8192) | `supported-but-unverified` | Shipped configs use 512 (64 for the `a6_f25`/`a6_f26` samples). |
| Qwen2 sliding-window / z_loss | `supported-but-unverified` | All shipped Qwen2 configs use `sliding_window_size: null`, `z_loss_enabled: false`. |
| Qwen2-MoE shared-expert | `supported-but-unverified` | All verified runs use `enable_shared_expert=false`. |
| Llama MQA | `supported-but-unverified` | Executed configs are GQA; MQA is verified only for StarCoder2 single-card. |
| `recompute_layer` (`a6_f05`, `a6_f08`) | `supported-but-unverified` | Config samples only. |
| DP2 same-seed two-round determinism | `supported-but-unverified` | Single-card determinism verified. |
| `zero_stage >= 1` | `supported-but-unverified` | All verified configs use `zero_stage: 0`; `blocked-by-upstream-public-bug` applies to DDP (`dp>1`) with `accumulate_grad_in_fp32: true` (`NotImplementedError` in `gradient_accumulator.py`). |
| Sequence parallel (`tp_mode: REDUCE_SCATTER`) | `supported-but-unverified` | All executed configs use `ALL_REDUCE`. |
| Async TP (`tp_linear_async_communication`) | `supported-but-unverified` | All verified configs use `false`; the untested 4-card samples `v3_llama_100` / `v4_qwen2_moe` set `true` (`v3_llama_100` is NOT RUNNABLE — see `examples/npu/README.md`). |
| Qwen2 sdpa / flex dense backend e2e | `supported-but-unverified` | Only rejection/wiring unit tests; the dense SDPA compute path is not executed; shipped configs use `flash_attention_2` + packed. |
| Cross-topology resume | `unsupported-declared` | Raises `CrossTopologyRandomStatesError`. |
| KV-cache / ring inference kernels / non-greedy samplers | `unsupported-declared` | Explicit `NotImplementedError`; only greedy is verified. |
| Ring attention / context parallel | `unsupported-declared` | Registry raisers. |
| Qwen2 dense document masking | `unsupported-declared` | Refused in the dense branch (shipped configs use the packed path). |
| `Qwen2 log_attn_probs` | `unsupported-declared` | Must be `false` (upstream default is `true`). |
| Qwen2 `_use_qkv_packed: false` + `flash_attention_2` | `blocked-by-upstream-public-bug` | Unbound `attn_output` in the upstream non-packed branch. |
| EP>1 | `blocked-by-upstream-public-bug` | Upstream `Qwen2MoELayer` lacks expert-parallel communication. |
| Multi-node | `unsupported-declared` | Refused before `install()`. |
| Single-machine world size > 2 | `supported-but-unverified` | WARNING only. |
| wandb metrics / S3 / profiler end-to-end | `supported-but-unverified` | Unit-level only for S3/profiler; no end-to-end run. |
| FP8 / eval / lighteval / Mamba / LLaMoE / doremi | `not-restored-by-scope` | Deliberately out of scope. |
| μP / custom dataloader / `qwen_moe` convert | `not-restored-by-scope` | Out of scope. |
| RMSNorm dtype coercion patch | `unsupported-declared` | Disabled registry entry. |
| nanoset pin-memory patch | `unsupported-declared` | `datatrove` not installed. |
| CUDA runtime | `supported-but-unverified` | Static proofs only (no GPU host); upstream CUDA path is untouched. |

## 7. Environment variables

| Variable | Read by | Meaning |
|---|---|---|
| `NANOTRON_DEVICE` | `bootstrap` / `opt_in` / entries / patches / shims / launchers | Explicit opt-in; normalized `npu` activates; unset / `cuda` is a pure no-op. |
| `NANOTRON_NPU_FUSED_FALLBACK` | `fallback` / fused kernels | `strict` (default) records and raises `FusedKernelFallbackError`; `record` is the escape hatch. |
| `NANOTRON_NPU_DETERMINISTIC` | `determinism` | Determinism switch, default on; `0/false/no/off` disables. |
| `NANOTRON_NPU_DETERMINISTIC_LEVEL` | `determinism` | CANN determinism level, default `2`. |
| `NANOTRON_NPU_PIN_MEMORY` | `patches.data` | `0`/`1` override the pin-memory probe. |
| `NANOTRON_NPU_RESTORE_RNG` | `patches.trainer` | Restore RNG state on resume; `=0` disables. |
| `NANOTRON_NPU_ALLOW_UNKNOWN_CHIP` | `platform` / `bootstrap` | Platform-gate escape hatch (`1/true/yes/on`). |
| `NANOTRON_NPU_ALLOW_MULTI_CARD` | `bootstrap` / entries | Multi-node refusal escape hatch (`1/true/yes/on`). |
| `NANOTRON_NPU_FORCE_SHIM` | `shims.install_all` | Force-install blocked shim families (`1/true/yes/on`). |
| `NANOTRON_NPU_COVERAGE_OUT` | `entry` | Coverage JSON output path (absolute, outside the repo; unset skips). |
| `NANOTRON_NPU_GEN_MAX_MICRO_BATCH_SIZE` | `generate_entry` / `bootstrap` / `patches.generation` | Runtime channel for `--max-micro-batch-size`; also gates the decode wrapper application. |
| `NANOTRON_NPU_TOKENIZER` | `r1_smollm2_real.sh` | Optional tokenizer path override for the disk-CLM launcher. |
| `NANOTRON_NPU_LOG_DIR` | `r1_smollm2_real.sh` | Log directory for the disk-CLM launcher (must be outside the repo). |
| `NANOTRON_NPU_SKIP_CLM_PREFLIGHT` | `r1_smollm2_real.sh` | `=1` bypasses the disk-CLM preflight guard. |
| `NANOTRON_NPU_SKIP_SEMANTIC_CHECK` | `r1_smollm2_real.sh` | `=1` bypasses the disk-CLM post-run semantic gate (diagnostics only). |
| `NANOTRON_NPU_BASE_PYTHON` | `setup_env.sh` | Base interpreter used to create `VENV`. |
| `NANOTRON_NPU_ENV_FINGERPRINT_OUT` | `selfcheck_env.py` | Optional path to write the environment fingerprint JSON. |
| `NANOTRON_NPU_ALLOW_EXISTING_VENV` | `setup_env.sh` | `=1` allows a non-empty existing `VENV` (WARNING). |
| `NANOTRON_NPU_CKPT_ROOT` | `examples/npu/*.yaml` / launchers | Out-of-repo checkpoint root; `${NANOTRON_NPU_CKPT_ROOT}` is rendered by the entry. |
| `NANOTRON_NPU_CORPUS_DIR` | `r1_smollm2_real.yaml` / `make_real_corpus.py` | Synthetic corpus directory (out-of-repo). |
| `NANOTRON_NPU_WEIGHTS_DIR` | `r1_smollm2_real.yaml` / launcher | Local weights directory (out-of-repo; required by the disk-CLM launcher). |
| `NANOTRON_NPU_A6_DATA_DIR` | `make_a6_tiny_data.py` | Tiny SFT/CLM data output root. |
| `NANOTRON_NPU_DEVICES` | launchers / `npu_probe.sh` | Explicit card list (skips probing). |
| `NANOTRON_NPU_PYTHON` | launchers | Venv Python interpreter. |
| `NANOTRON_NPU_CANN_PYTHONPATH` | `setup_env.sh` / `selfcheck_env.py` | Override the 4 CANN `PYTHONPATH` entries. |
| `NANOTRON_NPU_LD_LIBRARY_PATH` | `setup_env.sh` / `selfcheck_env.py` | Override the 4 CANN/driver `LD_LIBRARY_PATH` directories. |
| `ASCEND_HOME_PATH` | `setup_env.sh` / `selfcheck_env.py` | CANN toolkit directory (required). |
| `ASCEND_DRIVER_HOME` | `setup_env.sh` / `selfcheck_env.py` | Driver directory (defaults to `<parent>/driver`). |
| `ASCEND_RT_VISIBLE_DEVICES` | launchers / torchrun | Visible NPU cards. |
| `MASTER_ADDR` / `MASTER_PORT` | torchrun / `patches.distributed_` | Rendezvous address and port. |
| `HCCL_NPU_SOCKET_PORT_RANGE` | `tests_npu/conftest.py` / 2-card tests | HCCL socket port range for multi-process tests. |
| `TORCH_NPU_DEVICE_CAPABILITY` | `generate_entry` | Defaults to `8.0` for generation if unset. |
| `CUDA_DEVICE_MAX_CONNECTIONS` | `bootstrap._install_npu` | NPU-side `setdefault("1")`; not a CUDA code change. |
| `VENV` / `WH` / `WH2` | `setup_env.sh` | Target venv, wheelhouse, optional second wheelhouse (`NANOTRON_NPU_WHEELHOUSE` aliases `WH`). |
| `PYTHONPATH` / `LD_LIBRARY_PATH` | `setup_env.sh` / `selfcheck_env.py` | CANN runtime entries (4 + 4, see section 3.3). |
| `HF_HUB_OFFLINE` / `HF_DATASETS_OFFLINE` / `TRANSFORMERS_OFFLINE` | manual export (section 2.1); `r1_smollm2_real.sh` also exports the first two | Force offline tokenizer/dataset resolution (`run_config.sh` does not export them). |
| `PYTHONDONTWRITEBYTECODE` / `TMPDIR` | launchers / `entry` | Keep bytecode out of the repo; rendered configs/logs must stay outside the repo. |

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `import torch_npu` fails (`libascendcl` / `libhccl` not found) | Export the 4 `LD_LIBRARY_PATH` directories (section 3.3) or `NANOTRON_NPU_LD_LIBRARY_PATH`. |
| `NpuBootstrapError` / platform gate refusal | Non-`Ascend910B3` device, cross-major, pre-release or older CANN / `torch_npu`; use a supported triple or `NANOTRON_NPU_ALLOW_UNKNOWN_CHIP=1` (unverified). |
| `NpuMultiCardUnsupported` | Multi-node / unknown layout; use a single machine (world size <= 2) or `NANOTRON_NPU_ALLOW_MULTI_CARD=1`. |
| `FusedKernelFallbackError` | Unsupported fused shape; see the call-site table in 4.1; `NANOTRON_NPU_FUSED_FALLBACK=record` to continue with the torch path. |
| `ShimError` for `flash_attn` / `grouped_gemm` | A real package is importable; remove/block it or set `NANOTRON_NPU_FORCE_SHIM=1`. |
| `NotImplementedError` for Qwen2 attention probs | Set `log_attn_probs: false` in the config. |
| Garbled / scrambled generation | Use `--max-micro-batch-size 1`; default batch=2 hits the upstream `decode.py:314` axis bug. |
| `KeyError` / missing checkpoint on resume | The configured `resume_checkpoint_path` must exist; a missing local path silently falls back to a from-scratch run (check `start_iteration_step` in the log). |
| `CrossTopologyRandomStatesError` | Cross-topology resume is refused; resume with the same topology. |
| `TypeError` on old checkpoints | `load_lr_scheduler` expects `_last_lr` in scheduler state (newer torch). |
| `TypeError` from `NpuFusedAdamW` | `bf16` parameters with `torch_adam_is_fused: true` require `accumulate_grad_in_fp32: true`; fused AdamW accepts float32 / float16 parameters only. |

## 9. Uninstall / rollback

The NPU backend is opt-in. The 7 upstream files modified (all opt-in hooks, additive gates
or tiny documented fixes) are:

* `run_train.py`, `run_generate.py` — top-of-file `NANOTRON_DEVICE=npu` opt-in hooks;
* `src/nanotron/data/dataloader.py`, `src/nanotron/helpers.py`,
  `src/nanotron/serialize/optimizer.py` — opt-in-gated resume fixes;
* `README.md` — NPU entry pointer;
* `.pre-commit-config.yaml` — codespell ignore list adds `cann,tbe`.

`pyproject.toml` and upstream `tests/` are unchanged.

To roll back to plain upstream behaviour:

* unset `NANOTRON_DEVICE` (or set it to `cuda`) to run upstream behaviour without removing
  anything;
* to remove the NPU package from a checkout, delete `src/nanotron/npu/`, `tests_npu/`,
  `examples/npu/`, `docs/ascend_npu_training.md` and the NPU README entry, then revert the 7
  upstream files listed above (e.g. `git checkout <upstream-base> -- run_train.py
  run_generate.py src/nanotron/data/dataloader.py src/nanotron/helpers.py
  src/nanotron/serialize/optimizer.py README.md .pre-commit-config.yaml`);
* delete the venv, the wheelhouse and the out-of-repo checkpoint / corpus / log / coverage
  directories;
* remove development-only tools (`pre-commit`, `pylint`) if they were installed into the
  runtime venv.
