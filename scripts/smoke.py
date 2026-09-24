"""Local diagnostic CLI, not a HERA interface. No network assets or CPU fallback."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
DEFAULT_MODEL = ROOT / "assets/models/Qwen3-VL-8B-Instruct" / REVISION
PINS = {"torch": "2.10.0+cu130", "torchvision": "0.25.0+cu130", "transformers": "4.57.6"}


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def memory():
    fields = ("MemTotal", "MemAvailable", "MemFree", "Cached", "SwapTotal")
    return {k: int(v.strip().split()[0]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
            for k, v in [line.split(":", 1)] if k in fields}


def command(args):
    try:
        result = subprocess.run(args, text=True, capture_output=True, timeout=15)
        return {"command": args, "returncode": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr}
    except Exception as exc:
        return {"command": args, "error": str(exc)}


def hardware():
    return {"utc": datetime.now(timezone.utc).isoformat(), "memory_bytes": memory(),
            "commands": [command(args) for args in [
                ["nvidia-smi"], ["nvidia-smi", "--query-gpu=name,uuid,driver_version,compute_cap,memory.total,memory.used,memory.free", "--format=csv"],
                ["uname", "-a"], ["lscpu"], ["nvcc", "--version"],
                ["dpkg-query", "-W", "nvidia-jetpack", "nvidia-l4t-core", "cuda-toolkit-13-2", "libcudnn9-cuda-13"],
            ]], "os_release": Path("/etc/os-release").read_text(),
            "tegra_release": Path("/etc/nv_tegra_release").read_text()}


def verify_assets(model_path):
    if not model_path.is_dir():
        raise FileNotFoundError(f"Local model directory is missing: {model_path}; run provisioning explicitly.")
    manifest = json.loads((ROOT / "model-manifest.json").read_text())
    if manifest["revision"] != REVISION:
        raise ValueError("Model revision differs from the approved revision")
    for item in manifest["files"]:
        path = model_path / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise FileNotFoundError(f"Missing or wrong-size local asset: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != item["sha256"]:
            raise ValueError(f"Asset digest mismatch: {path}")
    fixture = json.loads((ROOT / "fixture-manifest.json").read_text())
    path = ROOT / "assets/fixtures/shapes.png"
    if hashlib.sha256(path.read_bytes()).hexdigest() != fixture["sha256"]:
        raise ValueError("Fixture digest mismatch")
    return {"model_revision": REVISION, "verified_files": len(manifest["files"]),
            "fixture_sha256": fixture["sha256"], "verification": "SHA-256 of all model assets and fixture"}


def block_network(attempts):
    """Application-level Python socket guard; NOT OS network isolation."""
    def audit(event, args):
        if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo", "socket.gethostbyname"}:
            attempts.append({"event": event, "arguments": repr(args)})
            raise RuntimeError(f"Application-level offline guard blocked {event}")
    sys.addaudithook(audit)
    try:
        with socket.socket() as sock:
            sock.connect(("192.0.2.1", 443))
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Offline guard self-test failed")
    if len(attempts) != 1:
        raise RuntimeError("Unexpected offline-guard self-test result")


def worker(args):
    started = time.perf_counter()
    report = {"status": "running", "pid": os.getpid(), "requests": [], "model_load_count": 0,
              "offline_scope": "Application-level Python socket blocking, not OS isolation; native libraries are not sandboxed.",
              "qualification": "Synthetic functional vision smoke test, not real-world perception qualification.",
              "socket_attempts": [], "startup_seconds": {}}
    model = processor = inputs = outputs = generated = probe = product = None
    hooks = []
    torch = None
    try:
        block_network(report["socket_attempts"])
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                          HF_HOME=str(ROOT / ".cache/huggingface"), TOKENIZERS_PARALLELISM="false",
                          DISABLE_ADDMM_CUDA_LT="1")
        for package, expected in PINS.items():
            actual = importlib.metadata.version(package)
            if actual != expected:
                raise RuntimeError(f"Version mismatch: {package} {actual} != {expected}")
        import torch
        import psutil
        from PIL import Image
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, GenerationConfig
        report["startup_seconds"]["imports"] = time.perf_counter() - started
        torch.set_num_threads(4)
        torch.manual_seed(0)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; CPU fallback is prohibited")
        torch.cuda.set_device(0)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 unsupported")
        if "sm_110" not in torch.cuda.get_arch_list():
            raise RuntimeError("This CUDA wheel does not list sm_110")
        report["cuda"] = {"name": torch.cuda.get_device_name(0), "capability": torch.cuda.get_device_capability(0),
                          "compiled_architectures": torch.cuda.get_arch_list(), "runtime": torch.version.cuda,
                          "cudnn": torch.backends.cudnn.version(), "bf16_supported": True}
        with torch.inference_mode():
            probe = torch.ones((16, 16), dtype=torch.bfloat16, device="cuda:0")
            product = probe @ probe
            torch.cuda.synchronize()
            if not product.is_cuda or not torch.all(product == 16).item():
                raise RuntimeError("CUDA BF16 operation did not produce the expected result")
        report["cuda"]["bf16_matmul_verified"] = True
        with torch.inference_mode():
            product = torch.nn.functional.linear(probe, probe, torch.ones(16, dtype=torch.bfloat16, device="cuda:0"))
            torch.cuda.synchronize()
            if not product.is_cuda or not torch.all(product == 17).item():
                raise RuntimeError("CUDA BF16 biased-linear operation failed")
        report["cuda"]["bf16_biased_linear_verified"] = True
        probe = product = None

        def sample():
            result = {"allocated_bytes": torch.cuda.memory_allocated(), "reserved_bytes": torch.cuda.memory_reserved(),
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                      "rss_bytes": psutil.Process().memory_info().rss, "system": memory()}
            try:
                free, total = torch.cuda.mem_get_info()
                result["cuda_driver_free_bytes"] = free
                result["cuda_driver_total_bytes"] = total
            except Exception as exc:
                result["cuda_driver_memory_unavailable"] = str(exc)
            return result

        report["memory_before_load"] = sample()
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(str(args.model), local_files_only=True, trust_remote_code=False)
        report["startup_seconds"]["processor_load"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(args.model), local_files_only=True, trust_remote_code=False,
            dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa",
        ).eval()
        report["model_load_count"] += 1
        torch.cuda.synchronize()
        report["startup_seconds"]["model_load"] = time.perf_counter() - t0
        report["startup_seconds"]["worker_to_ready"] = time.perf_counter() - started
        report["startup_seconds"]["process_launch_to_ready"] = time.perf_counter() - args.launch_time
        if any(p.device.type != "cuda" for p in model.parameters()):
            raise RuntimeError("Non-CUDA model parameters detected")
        if any(p.device.type != "cuda" for p in model.buffers()):
            raise RuntimeError("Non-CUDA model buffers detected")
        report["placement"] = {"parameter_devices": sorted({str(p.device) for p in model.parameters()}),
                               "buffer_devices": sorted({str(p.device) for p in model.buffers()}),
                               "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
                               "parameter_count": sum(p.numel() for p in model.parameters()),
                               "device_map": model.hf_device_map}
        report["memory_after_load"] = sample()
        generation_config = GenerationConfig(
            max_new_tokens=128, do_sample=False, num_beams=1, use_cache=True,
            eos_token_id=model.generation_config.eos_token_id,
            pad_token_id=model.generation_config.pad_token_id,
            bos_token_id=model.generation_config.bos_token_id,
        )
        report["configuration"] = {"model_path": str(args.model), "revision": REVISION, "dtype": "bfloat16",
                                   "attention": "sdpa", "device_map": {"": "cuda:0"}, "batch_size": 1,
                                   "max_input_tokens": 4096, "seed": 0, "torch_cpu_threads": 4,
                                   "generation": generation_config.to_dict(), "use_model_defaults": False,
                                   "image_processor": processor.image_processor.to_dict(),
                                   "model_config": model.config.to_dict(),
                                   "environment": {k: os.environ.get(k) for k in ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HOME", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "TOKENIZERS_PARALLELISM", "DISABLE_ADDMM_CUDA_LT"]}}
        current = {}

        def tensor_devices(value):
            if isinstance(value, torch.Tensor):
                return {str(value.device)}
            if isinstance(value, dict):
                return set().union(*(tensor_devices(x) for x in value.values()), set())
            if isinstance(value, (list, tuple)):
                return set().union(*(tensor_devices(x) for x in value), set())
            return set()

        def hook(name):
            def record(module, positional, keyword, output):
                item = current.setdefault(name, {"calls": 0, "input_devices": set(), "output_devices": set()})
                item["calls"] += 1
                item["input_devices"].update(tensor_devices(positional) | tensor_devices(keyword))
                item["output_devices"].update(tensor_devices(output))
            return record

        hooks.append(model.model.visual.register_forward_hook(hook("vision"), with_kwargs=True))
        hooks.append(model.model.language_model.register_forward_hook(hook("language"), with_kwargs=True))
        model_identity = id(model)
        weight_pointer = next(model.parameters()).data_ptr()
        text_prompt = "What is 2 + 2? Answer with only the digit."
        vision_prompt = "Describe the two colored shapes in this image, including each shape's color and whether it is on the left or right."
        for index, kind in enumerate(["text", "vision", "text", "vision"], 1):
            current.clear()
            t0 = time.perf_counter()
            prompt = text_prompt if kind == "text" else vision_prompt
            content = [{"type": "text", "text": prompt}]
            if kind == "vision":
                with Image.open(ROOT / "assets/fixtures/shapes.png") as img:
                    content.insert(0, {"type": "image", "image": img.convert("RGB")})
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt",
            ).to("cuda:0")
            n_input = inputs["input_ids"].shape[-1]
            if n_input > 4096:
                raise RuntimeError("Smoke input exceeds 4096 tokens")
            if kind == "vision" and "pixel_values" not in inputs:
                raise RuntimeError("Vision input was not processed")
            torch.cuda.synchronize()
            preprocessing = time.perf_counter() - t0
            torch.cuda.reset_peak_memory_stats()
            start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            start_event.record()
            with torch.inference_mode():
                outputs = model.generate(**inputs, generation_config=generation_config,
                                         use_model_defaults=False, do_sample=False)
            end_event.record()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            generated = outputs[:, n_input:]
            answer = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
            if id(model) != model_identity or next(model.parameters()).data_ptr() != weight_pointer:
                raise RuntimeError("Model identity changed across requests")
            for component in ["language"] + (["vision"] if kind == "vision" else []):
                proof = current[component]
                if proof["output_devices"] != {"cuda:0"}:
                    raise RuntimeError(f"CUDA forward evidence missing for {component}: {proof}")
            passed = answer == "4" if kind == "text" else all(
                word in answer.lower() for word in ["red", "circle", "left", "blue", "square", "right"])
            entry = {"index": index, "kind": kind, "prompt": prompt, "answer": answer,
                     "semantic_smoke_pass": passed, "pid": os.getpid(), "model_identity": model_identity,
                     "first_weight_pointer": weight_pointer, "input_tokens": n_input,
                     "image_tokens": int((inputs["input_ids"] == model.config.image_token_id).sum().item()),
                     "image_grid_thw": inputs["image_grid_thw"].tolist() if "image_grid_thw" in inputs else None,
                     "output_tokens_including_eos": generated.shape[-1], "hit_output_limit": generated.shape[-1] == 128,
                     "preprocessing_seconds": preprocessing, "generation_seconds": elapsed,
                     "cuda_event_elapsed_ms": start_event.elapsed_time(end_event),
                     "cuda_event_note": "Stream elapsed time includes CPU dispatch gaps; not a kernel-only timing.",
                     "input_tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype), "device": str(v.device)} for k, v in inputs.items() if isinstance(v, torch.Tensor)},
                     "forward_evidence": {k: {a: sorted(b) if isinstance(b, set) else b for a, b in v.items()} for k, v in current.items()},
                     "memory": sample()}
            report["requests"].append(entry)
            save(args.evidence / "worker.json", report)
            print(json.dumps({k: entry[k] for k in ["index", "kind", "answer", "generation_seconds", "output_tokens_including_eos", "semantic_smoke_pass"]}), flush=True)
            inputs = outputs = generated = None
            if not passed:
                raise RuntimeError(f"Semantic smoke check failed for request {index}")
        if len(report["socket_attempts"]) != 1:
            raise RuntimeError("Unexpected socket attempt during inference")
        report["status"] = "passed"
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], file=sys.stderr, flush=True)
    finally:
        for handle in hooks:
            handle.remove()
        model = processor = inputs = outputs = generated = probe = product = None
        import gc
        gc.collect()
        if torch is not None and torch.cuda.is_initialized():
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                report["cleanup"] = {"allocated_bytes": torch.cuda.memory_allocated(), "reserved_bytes": torch.cuda.memory_reserved()}
            except Exception as exc:
                report["cleanup_error"] = str(exc)
        report["worker_total_seconds"] = time.perf_counter() - started
        save(args.evidence / "worker.json", report)
    return 0 if report["status"] == "passed" else 1


def supervise(args):
    verification = verify_assets(args.model)
    if args.validate_assets:
        print(json.dumps(verification, indent=2))
        return 0
    if not args.gpu_window_confirmed:
        raise RuntimeError("Coordinate a GPU testing window with the user before passing --gpu-window-confirmed")
    args.evidence.mkdir(parents=True, exist_ok=False)
    save(args.evidence / "assets-verified.json", verification)
    save(args.evidence / "hardware-before.json", hardware())
    versions = {d.metadata["Name"]: {"version": d.version,
                "license": d.metadata.get("License-Expression") or d.metadata.get("License")}
                for d in importlib.metadata.distributions()}
    save(args.evidence / "dependencies.json", {"python": sys.version, "executable": sys.executable, "packages": versions})
    sources = [*sorted((ROOT / "scripts").glob("*.py")), ROOT / "scripts/setup.sh",
               ROOT / "requirements.in", ROOT / "provisioning.in", ROOT / "requirements.lock",
               ROOT / "provisioning.lock", ROOT / "model-manifest.json", ROOT / "fixture-manifest.json"]
    save(args.evidence / "source-digests.json", {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
         for p in sources})
    started = time.perf_counter()
    for directory in ["tmp", "torch", "cuda", "xdg"]:
        (ROOT / ".cache" / directory).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               CUDA_VISIBLE_DEVICES="0", HF_HOME=str(ROOT / ".cache/huggingface"), PYTHONUNBUFFERED="1",
               HF_HUB_CACHE=str(ROOT / ".cache/huggingface/hub"),
               HF_ASSETS_CACHE=str(ROOT / ".cache/huggingface/assets"),
               HF_TOKEN_PATH=str(ROOT / ".cache/huggingface/no-inference-token"),
               DISABLE_ADDMM_CUDA_LT="1",
               TORCH_HOME=str(ROOT / ".cache/torch"), CUDA_CACHE_PATH=str(ROOT / ".cache/cuda"),
               XDG_CACHE_HOME=str(ROOT / ".cache/xdg"), TMPDIR=str(ROOT / ".cache/tmp"))
    for key in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "PYTHONPATH", "PYTHONHOME"]:
        env.pop(key, None)
    process = None
    reason = "normal"
    try:
        with (args.evidence / "worker.log").open("w") as log:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", "--model", str(args.model),
                                        "--evidence", str(args.evidence), "--launch-time", str(started)],
                                       env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            print(f"Worker PID {process.pid}; evidence: {args.evidence}", flush=True)
            with (args.evidence / "gpu-samples.jsonl").open("w") as telemetry:
                while process.poll() is None:
                    sample = {"elapsed_seconds": time.perf_counter() - started, "memory_bytes": memory(),
                              "gpu": command(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,temperature.gpu", "--format=csv,noheader"])}
                    telemetry.write(json.dumps(sample) + "\n")
                    telemetry.flush()
                    if time.perf_counter() - started > 1200:
                        raise TimeoutError("Smoke run exceeded 20 minutes")
                    time.sleep(1)
    except (KeyboardInterrupt, TimeoutError) as exc:
        reason = type(exc).__name__
        if process is not None and process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    finally:
        # Scope cleanup strictly to the worker created by this supervisor.
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        save(args.evidence / "hardware-after.json", hardware())
        save(args.evidence / "supervisor.json", {"worker_pid": process.pid if process else None,
             "worker_exit_code": process.returncode if process else None, "termination": reason,
             "worker_process_absent": not Path(f"/proc/{process.pid}").exists() if process else None,
             "launch_to_exit_seconds": time.perf_counter() - started, "command": sys.argv})
    return process.returncode if process is not None and process.returncode is not None else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--evidence", type=Path, default=ROOT / "evidence" / datetime.now(timezone.utc).strftime("smoke-%Y%m%dT%H%M%SZ"))
    parser.add_argument("--validate-assets", action="store_true", help="CPU-only digest validation; no model imports or GPU access")
    parser.add_argument("--gpu-window-confirmed", action="store_true", help="Use only after coordinating this run's GPU window")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--launch-time", type=float, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.model = args.model.resolve()
    args.evidence = args.evidence.resolve()
    return worker(args) if args.worker else supervise(args)


if __name__ == "__main__":
    sys.exit(main())
