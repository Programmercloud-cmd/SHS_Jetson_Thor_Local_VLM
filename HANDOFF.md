# Handoff

Status: standalone local GPU text and vision inference **verified** on
2026-09-24. Four requests passed using one resident model, followed by verified
worker shutdown. No persistent model process or service remains. HERA integration
was not implemented. The approved model and dependency pins are unchanged.

## Reproduce

See [README.md](README.md) for provisioning, local asset verification, launch,
inference, and Ctrl+C shutdown commands. Coordinate a new GPU window before
another run. The successful run used:

```bash
cd /home/demo/dev/aris_voice_control/Qwen-Local-Runtime
.venv/bin/python scripts/smoke.py --gpu-window-confirmed
```

## Configuration and provenance

- Official model: `Qwen/Qwen3-VL-8B-Instruct`, revision
  `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`; Apache-2.0 per publisher model card.
  All 16 downloaded files were verified against publisher metadata; local SHA-256
  digests are in [model-manifest.json](model-manifest.json). Four weight shards
  total 17,534,339,512 bytes.
- Python 3.12.3; Transformers 4.57.6; PyTorch 2.10.0+cu130;
  torchvision 0.25.0+cu130; Accelerate 1.12.0; Pillow 12.1.0; psutil 7.2.1.
  Provisioning uses a separate Hugging Face Hub 1.32.0 environment; runtime Hub
  is 0.36.2. Full versions/licenses are in the run's `dependencies.json`, with
  hash-pinned installation inputs in `requirements.lock` and `provisioning.lock`.
- NVIDIA Thor, compute capability 11.0; 14 ARM CPU cores; Ubuntu 24.04.4;
  JetPack 7.2.1-b49 / L4T 39.2.0; kernel 6.8.12-1021-tegra; driver 595.78;
  installed CUDA toolkit 13.2.86. PyTorch uses its CUDA 13.0 dependencies and
  cuDNN 91501. Unified CPU/GPU memory is 131,856,928,768 bytes (~122.8 GiB).
- All 8,767,123,696 parameters are BF16 on `cuda:0`; buffers also reside on CUDA.
  No quantization or CPU/disk model offload. SDPA attention, batch one, seed zero,
  four CPU threads, greedy decoding, maximum 128 new tokens, input ceiling 4,096.
  Independent requests do not carry conversation state between calls.
- Worker-local `DISABLE_ADDMM_CUDA_LT=1` selects PyTorch's regular CUDA GEMM path
  for biased matrix multiplication. Inherited `LD_LIBRARY_PATH` was
  `/usr/local/cuda/lib64:`. Post-run static linker checks resolved the relevant
  CUDA libraries into this project's virtual environment; these checks are not
  a capture of the exited worker's memory maps.

## Smoke observations

Accepted evidence: [smoke-20260924T171600Z](evidence/smoke-20260924T171600Z/).
The [acceptance summary](evidence/smoke-20260924T171600Z/acceptance-summary.json)
records all checks passing. Full answers, settings, hooks, token counts, and
memory observations are in [worker.json](evidence/smoke-20260924T171600Z/worker.json).

Process launch to model ready: **15.835 s**, including imports (2.696 s),
processor loading (0.715 s), model loading (11.938 s), and GPU probes.
Launch through worker exit: 28.789 s.

| Request, in order | Input tokens | Output tokens | Preprocessing | Generation |
| --- | ---: | ---: | ---: | ---: |
| First text | 22 | 2 | 0.0153 s | 0.3677 s |
| First image + text | 226 | 77 | 0.0141 s | 5.5002 s |
| Repeated text | 22 | 2 | 0.0008 s | 0.1403 s |
| Repeated image + text | 226 | 77 | 0.0076 s | 5.2373 s |

Output counts include EOS; image requests include 192 image tokens in their
input counts. No response reached the output cap. Both text answers were `4`.
Both vision answers correctly associated the **red circle with the left** and
the **blue square with the right**; outputs were reviewed, not just keyword-tested.

CUDA BF16 matrix multiplication and biased-linear probes passed. Recorded
vision and language forward inputs/outputs were on `cuda:0`, and sampled GPU
utilization reached 98%. One model load, unchanged model identity and first-weight
pointer, and the same worker PID establish resident reuse across all four requests.

Peak CUDA allocated memory was **16.415 GiB**, peak reserved **16.469 GiB**.
Maximum sampled process RSS was 1.913 GiB; this is not total unified GPU memory
consumption. Minimum request-time system available memory was approximately
96.8 GiB. `nvidia-smi` does not expose usable memory totals on this platform.

Explicit cleanup returned CUDA allocations to the pre-model baseline of
8.125 MiB; the remaining context/workspace ended with the worker. Worker PID
74572 exited normally with code zero and was confirmed absent. Before/after
GPU process lists contained only the desktop processes, and post-run sampled GPU
utilization was zero. System available memory was approximately 115 GiB both
before and after the run. No unrelated process was stopped or modified.

## Compatibility notes and limitations

- The first attempt passed text but failed vision in cuBLASLt's biased-matmul
  heuristic (`CUBLAS_STATUS_NOT_INITIALIZED`). Its evidence is retained in
  [smoke-20260924T171250Z](evidence/smoke-20260924T171250Z/), not used as final
  acceptance measurements. The supported PyTorch environment switch above
  resolved the failure without changing pins, vendor code, or global settings.
  The final runner also explicitly prevents model defaults from enabling sampling.
- The official cuSPARSELt 0.8.0 wheel's internal `manylinux2014_sbsa` tag triggers
  one `uv pip check` platform warning. The setup's narrow check accepts only this
  diagnostic after verifying version, host, wheel tag, and AArch64 ELF header.
  Vendor files remain untouched; raw `uv pip check` is not warning-free.
  See [environment-check.json](evidence/environment-check.json).
- Inference used already-provisioned local assets, offline environment settings,
  and a self-tested Python socket audit guard. Only the guard's deliberate blocked
  self-test was recorded; no other Python network attempt occurred. This is
  **application-level offline verification, not OS network isolation** and does
  not sandbox native libraries.
- The image is an original Pillow-generated 512×384 fixture with recorded geometry
  and hashes in [fixture-manifest.json](fixture-manifest.json). It is a
  **synthetic functional vision smoke test, not real-world perception qualification**.
- Timings are smoke measurements, not a benchmark or production latency guarantee.
  Asset hashing occurs before the startup clock and warms filesystem caches.
  GPU event times include CPU dispatch gaps. No optimization sweep was performed.
- The Hugging Face token is consumed only during provisioning, never loaded by
  inference. A literal-token scan found no exposure in generated text artifacts
  or Xet logs. Keep `.env.secrets` private; it is ignored by Git.

Provisioning recovered from network/DNS interruptions using the same approved
pins. No remaining blocker prevents this verified standalone smoke workflow.
No HERA protocol, adapter, mission state, tool execution, microphone/ASR, robot
integration, commits, pushes, or global system changes were introduced.
