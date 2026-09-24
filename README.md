# Qwen Local Runtime

Standalone local Qwen text/vision inference on NVIDIA Jetson Thor. This project
does not define HERA's backend interface or provide an agent, tool execution,
conversation manager, robot integration, or microphone/ASR functionality.

Verified on 2026-09-24: GPU text and vision inference, four-request resident
reuse, application-level offline checks, and worker cleanup all passed.
See [HANDOFF.md](HANDOFF.md) for measured results and retained evidence.

## Approved configuration

| Component | Pin |
| --- | --- |
| Official publisher/model | `Qwen/Qwen3-VL-8B-Instruct` |
| Model revision | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` |
| Model license | Apache-2.0, declared in the publisher's model card |
| Precision | BF16, no quantization, all model components on `cuda:0` |
| Runtime | Transformers `4.57.6`, PyTorch `2.10.0+cu130` |
| Vision dependency | torchvision `0.25.0+cu130` |
| Python | CPython `3.12.3`, isolated virtual environments |
| Attention | PyTorch SDPA, no external FlashAttention build |
| Provisioning CLI | Hugging Face Hub `1.32.0`, separate environment |

The model contains 8,767,123,696 BF16 parameters and four weight shards totaling
17,534,339,512 bytes (17.53 GB / 16.33 GiB). This revision has no separate LICENSE
file; its model-card declaration is recorded with provenance. Asset SHA-256
digests and publisher verification are in `model-manifest.json`. Dependencies are
pinned with hashes in `requirements.lock` and `provisioning.lock`. Torch and
torchvision use exact official ARM64 wheel URLs; other dependencies use PyPI.

Observed host: NVIDIA Thor, compute capability 11.0; 14 ARM CPU cores; Ubuntu
24.04.4; JetPack 7.2.1 / L4T 39.2.0; driver 595.78; CUDA toolkit 13.2.86. PyTorch
supplies its own CUDA 13.0 user-space dependencies. Approximately 122 GiB RAM is
shared by CPU and GPU, not a separate VRAM pool. `nvidia-smi` GPU memory totals
are unsupported. No global driver, toolkit, power, clock, or permission changes
are required.

## Provision once (network required, no GPU workload)

```bash
cd /home/demo/dev/aris_voice_control/Qwen-Local-Runtime
bash scripts/setup.sh
.venv-provision/bin/python scripts/provision.py
```

Setup uses the installed `uv` and `/usr/bin/python3.12`, creating `.venv` and
`.venv-provision` with project-local caches. Existing lock files are used
unchanged. Keep these environments separate: this Transformers version requires
Hub below 1.0. No sibling repository or environment is used.

The upstream cuSPARSELt 0.8.0 ARM64 wheel has an internal
`manylinux2014_sbsa` tag. `uv pip check` therefore reports one platform warning
despite the included library being an AArch64 ELF. Setup accepts only that exact
single warning after checking the package version, tag, host, and ELF architecture;
all other dependency failures remain fatal. Vendor files and pins are unchanged.
The diagnostic is preserved in `evidence/environment-check.json`. This metadata
exception does not replace actual GPU verification.

Provisioning downloads the pinned revision into
`assets/models/Qwen3-VL-8B-Instruct/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`.
It compares shard SHA-256 hashes and small-file Git blob hashes against publisher
metadata, then records SHA-256 hashes for every file. Retry the same command
after interrupted downloads. Both Xet and HTTP attempts encountered transient
network/DNS failures during setup. Xet is the default transfer method; set
`HF_HUB_DISABLE_XET=1` for the supported HTTP fallback. Completed assets are reused;
this CLI version may restart partial files across process restarts. Provisioning
also generates the image fixture and records installed versions.

For authenticated provisioning, put `HF_TOKEN` in this workspace's
`.env.secrets` (optionally quoted, optionally prefixed with `export`). This file
is ignored by Git and is parsed without shell evaluation. The token is passed
only to provisioning through an environment variable; it is not saved in
manifests or command arguments, and downloader output is redacted defensively.
Inference does not read the file and removes inherited Hugging Face tokens.

CPU-only asset verification:

```bash
.venv/bin/python scripts/smoke.py --validate-assets
```

## Launch and inference

Coordinate a GPU testing window with the machine's owner before every run; the
voice project may be qualifying this GPU. The flag below records operator
intent, not a scheduler reservation or hardware lock.

```bash
.venv/bin/python scripts/smoke.py --gpu-window-confirmed
```

Optional explicit model and evidence paths:

```bash
.venv/bin/python scripts/smoke.py --gpu-window-confirmed \
  --model /home/demo/dev/aris_voice_control/Qwen-Local-Runtime/assets/models/Qwen3-VL-8B-Instruct/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --evidence /home/demo/dev/aris_voice_control/Qwen-Local-Runtime/evidence/my-smoke-run
```

Choose a fresh evidence directory. The supervisor prints the worker PID and
evidence location; `worker.log` records answers as requests complete.

One model load serves four independent requests: text, image-plus-text, text,
image-plus-text. Configuration: greedy decoding, 128 maximum new tokens,
4,096 input-token ceiling, batch size one, seed zero, four CPU threads. CUDA
placement, a BF16 CUDA operation, vision/language forward calls, CUDA events,
and sampled GPU utilization provide execution evidence. Reuse is model
residency, not persistent conversation management.

Inference uses absolute local paths, `local_files_only=True`, offline settings,
and no remote code. A self-tested Python audit hook blocks socket connections,
DNS resolution, and send-to attempts. This is **application-level offline
verification, not OS network isolation**; native libraries are not sandboxed.
No inference path calls provisioning. Missing assets or unavailable CUDA cause
failure rather than downloads or CPU fallback. Tokenization and image
preprocessing normally use the CPU.

The launcher sets `DISABLE_ADDMM_CUDA_LT=1` for its own worker. The first GPU run
passed text inference but the vision encoder hit `CUBLAS_STATUS_NOT_INITIALIZED`
in cuBLASLt's biased-matrix-multiply heuristic. This existing PyTorch 2.10 switch
uses the regular CUDA GEMM path for that operation. It changes neither package
versions nor vendor code and does not enable CPU fallback. The smoke probe also
checks a BF16 CUDA linear operation with bias. Greedy decoding is enforced with
`use_model_defaults=False` and `do_sample=False` so the model's sampling defaults
cannot override it.

## Shutdown and evidence

Normal completion releases model references and CUDA cached allocations, exits
the worker, and verifies its process disappeared. Press **Ctrl+C** in the
supervisor terminal to interrupt; it signals only its own worker and escalates
to termination if needed. A run also has a 20-minute timeout. No persistent
service, port, or detached model process is created.

Evidence includes asset/source hashes, versions/licenses, hardware before/after,
sampled utilization, complete model/generation settings, answers, token counts,
timings, memory, resident identity, and cleanup. CUDA event elapsed time includes
CPU dispatch gaps, not just kernel time. Startup includes the CUDA probe;
import, processor-load, model-load, and readiness times are separated. Asset
hashing precedes the worker startup clock. Disk caches are not flushed, so these
are not guaranteed cold-storage measurements. Shared-memory page cache and
desktop GPU allocations can remain after worker exit.

The local `assets/fixtures/shapes.png` contains a red circle on the left and a
blue square on the right, generated with Pillow. Geometry and generator/image
digests are in `fixture-manifest.json`. This is a **functional vision smoke test,
not real-world perception qualification**. Automated checks require expected
words; retained outputs also need review for correct associations.

Measurements are smoke observations, not broad benchmarks or HERA latency
guarantees. See `HANDOFF.md` for measured results, status, and limitations.

## Official references

- [Pinned Qwen model](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b)
- [Qwen3-VL Transformers documentation](https://huggingface.co/docs/transformers/v4.57.3/model_doc/qwen3_vl)
- [PyTorch CUDA 13.0 ARM64 build architecture configuration](https://github.com/pytorch/pytorch/blob/v2.10.0/.ci/manywheel/build_cuda.sh)
- [Official PyTorch releases](https://pytorch.org/get-started/previous-versions/)
- [Pinned PyTorch addmm CUDA selection switch](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/cuda/Blas.cpp)
- [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)
- [Hugging Face offline settings](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables)
