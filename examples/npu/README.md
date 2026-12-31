# `examples/npu/` — Ascend NPU configs and launchers

> **Scope**: single-machine single-card / two-card training (world size <= 2) and
> KV-cache-free text generation (batch=1 via `--max-micro-batch-size 1`) on Ascend 910B3 (A2).
> Single-machine world size > 2 is untested (WARNING only); multi-node is refused.
> Full installation, platform gate, model/feature matrix and troubleshooting live in
> `docs/ascend_npu_training.md`.

Contents: **27 YAML configs**, **7 shell scripts**, **4 Python files**,
`requirements-npu.txt` (runtime pins), and `requirements-npu-dev.txt` (dev-only tools
`pre-commit` / `pylint`, not part of the runtime pin set). All files here are new (no
upstream example file was modified).

## 1. Launch

```shell
export NANOTRON_DEVICE=npu
export NANOTRON_NPU_CKPT_ROOT=<out-of-repo checkpoint root>
export ASCEND_HOME_PATH=<CANN install directory>
export PYTHONPATH=<4 CANN entries, see docs/ascend_npu_training.md section 3.3>
export LD_LIBRARY_PATH=<4 CANN/driver directories, see docs/ascend_npu_training.md section 3.3>
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Recommended: upstream script entry
ASCEND_RT_VISIBLE_DEVICES=<free card id> \
  <venv>/bin/torchrun --nproc_per_node=1 --master-addr 127.0.0.1 --master-port <free port> \
  run_train.py --config-file examples/npu/v1_llama.yaml

# Optional launcher (does NOT export CANN env: export ASCEND_HOME_PATH / PYTHONPATH /
# LD_LIBRARY_PATH first, see docs sections 2.1 / 3.3; it exports only NANOTRON_DEVICE,
# PYTHONDONTWRITEBYTECODE and ASCEND_RT_VISIBLE_DEVICES, and probes cards/ports)
NANOTRON_NPU_PYTHON=<venv>/bin/python bash examples/npu/run_config.sh examples/npu/v1_llama.yaml

# Disk-CLM path (`r1_smollm2_real.sh`; requires a local weights directory)
NANOTRON_NPU_PYTHON=<venv>/bin/python NANOTRON_NPU_WEIGHTS_DIR=<weights-dir> bash examples/npu/r1_smollm2_real.sh

# Generation (no KV cache, greedy, batch=1)
ASCEND_RT_VISIBLE_DEVICES=<free card id> \
  <venv>/bin/torchrun --nproc_per_node=1 --master-addr 127.0.0.1 --master-port <free port> \
  run_generate.py --ckpt-path <out-of-repo checkpoint> --max-new-tokens 32 --max-micro-batch-size 1
```

The historical launchers (`c12_v3_llama_100.sh`, `c13_v4_qwen2_moe.sh`,
`c14_a6_f08_pp2_1f1b.sh`) are historical samples kept for reference only and are **not**
supported paths. The config used by `c12_v3_llama_100.sh` (`v3_llama_100.yaml`) is known
**not runnable** (see the config table below).

## 2. Config table

| Config | Model | dp/tp/pp/cp/ep | Processes | train_steps | Purpose |
|---|---|---|---|---|---|
| `a6_f05.yaml` | Llama | 2/1/1/1/1 | 2 | 10 | sample (recompute_layer; unverified) |
| `a6_f08_pp2_1f1b.yaml` | Llama | 1/1/2/1/1 | 2 | 10 | sample (PP=2 1F1B; recompute_layer; unverified) |
| `a6_f13.yaml` | Llama | 2/1/1/1/1 | 2 | 2 | sample (zero_stage 1 + fp32; blocked by upstream bug; not runnable) |
| `a6_f16_tie_off.yaml` | Llama | 1/1/1/1/1 | 1 | 3 | tied-weights off |
| `a6_f16_tie_on.yaml` | Llama | 1/1/1/1/1 | 1 | 3 | tied-weights on |
| `a6_f19.yaml` | Qwen2 | 1/1/1/1/1 | 1 | 3 | full attention reference (no sliding window) |
| `a6_f25.yaml` | Llama | 1/1/1/1/1 | 1 | 3 | SFT shape (dummy data) |
| `a6_f26.yaml` | Llama | 1/1/1/1/1 | 1 | 3 | CLM shape (dummy data) |
| `config_tiny_llama_npu.yaml` | Llama | 1/1/1/1/1 | 1 | 10 | single-card quickstart |
| `r1_smollm2_real.yaml` | Llama (SmolLM2-135M shape) | 1/1/1/1/1 | 1 | 200 | disk CLM corpus (random-init weights) |
| `two_card_llama_dp2.yaml` | Llama | 2/1/1/1/1 | 2 | 30 | verified two-card DP=2 |
| `two_card_llama_pp2.yaml` | Llama | 1/1/2/1/1 | 2 | 30 | verified two-card PP=2 |
| `two_card_llama_tp2.yaml` | Llama | 1/2/1/1/1 | 2 | 30 | verified two-card TP=2 |
| `two_card_qwen2_dp2.yaml` | Qwen2 | 2/1/1/1/1 | 2 | 30 | verified two-card DP=2 |
| `two_card_qwen2_moe_dp2.yaml` | Qwen2-MoE (EP=1) | 2/1/1/1/1 | 2 | 30 | verified two-card DP=2 |
| `two_card_qwen2_moe_pp2.yaml` | Qwen2-MoE (EP=1) | 1/1/2/1/1 | 2 | 30 | verified two-card PP=2 |
| `two_card_qwen2_moe_tp2.yaml` | Qwen2-MoE (EP=1) | 1/2/1/1/1 | 2 | 30 | verified two-card TP=2 |
| `two_card_qwen2_tp2.yaml` | Qwen2 | 1/2/1/1/1 | 2 | 30 | verified two-card TP=2 |
| `two_card_starcoder2_dp2.yaml` | StarCoder2 (GQA) | 2/1/1/1/1 | 2 | 30 | verified two-card DP=2 |
| `two_card_starcoder2_tp2.yaml` | StarCoder2 (GQA) | 1/2/1/1/1 | 2 | 30 | verified two-card TP=2 |
| `v1_llama.yaml` | Llama | 1/1/1/1/1 | 1 | 30 | verified single-card baseline |
| `v1_qwen2.yaml` | Qwen2 | 1/1/1/1/1 | 1 | 30 | verified single-card baseline |
| `v3_llama_100.yaml` | Llama | 2/2/1/1/1 | 4 | 100 | sample (4 cards; NOT RUNNABLE: fused AdamW + bf16 requires accumulate_grad_in_fp32: true; zero_stage 1 + fp32 is an upstream NotImplementedError) |
| `v4_qwen2_moe.yaml` | Qwen2-MoE (EP=1) | 2/2/1/1/1 | 4 | 30 | sample (4 cards; untested) |
| `v5_starcoder2.yaml` | StarCoder2 (MQA) | 1/1/1/1/1 | 1 | 30 | verified single-card baseline |
| `v6_resume.yaml` | Llama | 1/1/1/1/1 | 1 | 30 | resume from the single-card Llama baseline at step 10 |
| `v7_qwen2_moe_single_card.yaml` | Qwen2-MoE (EP=1) | 1/1/1/1/1 | 1 | 30 | verified single-card MoE |

## 3. Hard config constraints

### Tokenizer

* The tokenizer must resolve offline; `vocab_size` must match it. The shipped configs use the
  `gpt2` repo id (offline HF cache) or a local directory.
* Every Qwen2 config must set `log_attn_probs: false` (upstream default is `true` and is
  refused by the NPU attention kernel).
* Verified Qwen2-MoE configs use `enable_shared_expert: false` (the untested 4-card sample
  `v4_qwen2_moe.yaml` sets it to `true`; the shared-expert variant is unverified) and EP=1
  (EP>1 is an upstream limitation).
* Verified configs use `zero_stage: 0`; `accumulate_grad_in_fp32: true` with
  `zero_stage >= 1` on DDP (`dp > 1`) hits an upstream `NotImplementedError`.
* Qwen2 dense document masking is unsupported (`unsupported-declared`; shipped Qwen2 configs
  use the packed path); MQA + DDP is blocked by an upstream bug (`blocked-by-upstream-public-bug`).
* `${VAR}` placeholders are rendered by the NPU entry; the referenced variables must be
  exported (unset -> fail fast).

## 4. Environment variables used here

| Variable | Meaning |
|---|---|
| `NANOTRON_DEVICE` | Must be `npu` to activate the backend. |
| `NANOTRON_NPU_CKPT_ROOT` | Out-of-repo checkpoint root used by every YAML (`${NANOTRON_NPU_CKPT_ROOT}/...`). |
| `NANOTRON_NPU_CORPUS_DIR` | Synthetic corpus directory for the disk-CLM launcher (`${NANOTRON_NPU_CORPUS_DIR}`). |
| `NANOTRON_NPU_WEIGHTS_DIR` | Local weights directory for the disk-CLM launcher (`${NANOTRON_NPU_WEIGHTS_DIR}/SmolLM2-135M`). |
| `NANOTRON_NPU_DEVICES` | Explicit card list for the launchers (skips probing). |
| `NANOTRON_NPU_PYTHON` | Venv Python used by the launchers. |
| `ASCEND_HOME_PATH` / `ASCEND_DRIVER_HOME` | CANN toolkit / driver roots. |
| `ASCEND_RT_VISIBLE_DEVICES` | Visible NPU cards. |
| `MASTER_ADDR` / `MASTER_PORT` | Rendezvous address / port. |
| `NANOTRON_NPU_GEN_MAX_MICRO_BATCH_SIZE` | Runtime channel for `--max-micro-batch-size`. |
| `NANOTRON_NPU_FUSED_FALLBACK` | `strict` (default) or `record` escape hatch. |
| `NANOTRON_NPU_TOKENIZER` | Optional tokenizer path override for the disk-CLM launcher. |
| `NANOTRON_NPU_LOG_DIR` | Log directory for the disk-CLM launcher (must be outside the repo). |
| `NANOTRON_NPU_SKIP_CLM_PREFLIGHT` | `=1` bypasses the disk-CLM preflight guard. |
| `NANOTRON_NPU_SKIP_SEMANTIC_CHECK` | `=1` bypasses the disk-CLM post-run semantic gate (diagnostics only). |

## 5. Capability boundaries

See `docs/ascend_npu_training.md` section 6 for the full model/feature matrix and the
evidence-binding note (training / generation results were collected on commit `7bc51003`;
the final tree was re-verified by the CPU / NPU pytest suites, docs-facts, pre-commit and a
Qwen2 single-card resume re-run; the full matrix was not rerun on the final tree).
Highlights:

* `verified` (smoke scale): Llama (single/DP2/TP2/PP2), Qwen2 dense (single/TP2/DP2),
  Qwen2-MoE EP=1 (single/DP2/TP2/PP2), StarCoder2 (single MQA; DP2/TP2 GQA), SmolLM2-135M
  disk-CLM training and qualitative generation, tied weights (2-card pp=2 `clip_grad_norm`
  determinism test, 16 passed; the tie-on / tie-off configs only ran 3 steps in an earlier
  historical batch and were not rerun in the final batch), checkpoint save/load/resume
  (Llama single/TP2, Qwen2 single, Qwen2-MoE; Qwen2 single-card resume re-verified on the
  final tree; one early Qwen2 resume artifact was invalid; disk-CLM resume
  `compare_c15.py` exits 3 because only `random.global_state.torch_cpu` differs; see docs
  4.2), fused kernels with strict fallback, platform gate.
* `supported-but-unverified`: SFT end-to-end, long sequences (4096/8192), Qwen2-MoE
  shared-expert, Qwen2 sliding-window / z_loss, Llama MQA, recompute_layer samples,
  StarCoder2 generation, DP2 same-seed determinism, sequence parallel (`REDUCE_SCATTER`),
  async TP, `zero_stage >= 1` (verified configs use `zero_stage: 0`), single-machine world
  size > 2, wandb metrics / S3 / profiler end-to-end, CUDA runtime (static proofs only);
  Qwen2 sdpa/flex dense has only rejection/wiring unit tests — the dense SDPA compute path
  is not executed and shipped configs use `flash_attention_2` + packed.
* `unsupported-declared`: KV-cache, ring attention / context parallel, non-greedy samplers,
  FP8, eval, Qwen2 dense document masking, multi-node (refused), cross-topology resume.
* `blocked-by-upstream-public-bug`: EP>1 (`Qwen2MoELayer` lacks expert-parallel
  communication), MQA+DDP (`MQAColumnLinears` does not propagate gradients under DDP),
  Qwen2 `_use_qkv_packed: false` + `flash_attention_2`, DDP (`dp > 1`) with
  `accumulate_grad_in_fp32: true` and `zero_stage >= 1` (`NotImplementedError`).
* `not-restored-by-scope`: Mamba / LLaMoE, doremi, μP / custom dataloader / `qwen_moe`
  convert, lighteval.
