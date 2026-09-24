"""Online provisioning only. Never imported by inference."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
REPO = "Qwen/Qwen3-VL-8B-Instruct"
REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
MODEL = ROOT / "assets" / "models" / "Qwen3-VL-8B-Instruct" / REVISION
SHARDS = {
    "model-00001-of-00004.safetensors": "d5d0aef0eb170fc7453a296c43c0849a56f510555d3588e4fd662bb35490aefa",
    "model-00002-of-00004.safetensors": "8be88fb5501e4d5719a6d4cc212e6a13480330e74f3e8c77daa1a68f199106b5",
    "model-00003-of-00004.safetensors": "83de00eafe6e0d57ccd009dbcf71c9974d74df2f016c27afb7e95aafd16b2192",
    "model-00004-of-00004.safetensors": "0a88b98e9f96270973f567e6a2c103ede6ccdf915ca3075e21c755604d0377a5",
}


def provisioning_token():
    """Read only HF_TOKEN from the local secrets file; never evaluate shell code."""
    path = ROOT / ".env.secrets"
    token = os.environ.get("HF_TOKEN")
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[7:].lstrip()
            key, separator, value = line.partition("=")
            if separator and key.strip() == "HF_TOKEN":
                try:
                    parts = shlex.split(value, comments=True)
                except ValueError:
                    raise ValueError("Invalid HF_TOKEN quoting in .env.secrets") from None
                if len(parts) != 1 or not parts[0]:
                    raise ValueError("HF_TOKEN in .env.secrets must contain one nonempty value")
                token = parts[0]
    return token


def main():
    evidence = ROOT / "evidence" / "provisioning"
    evidence.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true"
    token = provisioning_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with urlopen(Request(url, headers=headers), timeout=60) as response:
        metadata = json.load(response)
    if metadata["sha"] != REVISION or metadata["cardData"]["license"] != "apache-2.0":
        raise RuntimeError("Publisher revision or license differs from the approved selection")
    (evidence / "publisher-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    env = dict(os.environ, HF_HOME=str(ROOT / ".cache" / "huggingface"), HF_HUB_DISABLE_TELEMETRY="1",
               HF_ENDPOINT="https://huggingface.co",
               HF_HUB_CACHE=str(ROOT / ".cache/huggingface/hub"),
               HF_XET_CACHE=str(ROOT / ".cache/huggingface/xet"),
               HF_TOKEN_PATH=str(ROOT / ".cache/huggingface/token"),
               HF_HUB_DISABLE_UPDATE_CHECK="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="0" if token else "1",
               HF_HUB_DISABLE_XET=os.environ.get("HF_HUB_DISABLE_XET", "0"),
               HF_HUB_DOWNLOAD_TIMEOUT="120", HF_HUB_ETAG_TIMEOUT="60")
    # Token is passed only through the download process environment, never argv.
    if token:
        env["HF_TOKEN"] = token
    else:
        env.pop("HF_TOKEN", None)
    env.pop("HUGGING_FACE_HUB_TOKEN", None)
    result = subprocess.run([
        str(ROOT / ".venv-provision/bin/hf"), "download", REPO,
        "--revision", REVISION, "--local-dir", str(MODEL), "--max-workers", "2",
    ], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    # Defensively redact the credential if an upstream error ever echoes it.
    print(result.stdout.replace(token, "[REDACTED]") if token else result.stdout, end="", flush=True)
    result.check_returncode()
    files = []
    for entry in metadata["siblings"]:
        name = entry["rfilename"]
        path = MODEL / name
        if not path.is_file() or path.stat().st_size != entry["size"]:
            raise RuntimeError(f"Missing or wrong-size asset: {name}")
        digest = hashlib.sha256()
        git_digest = hashlib.sha1(f"blob {entry['size']}\0".encode())
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
                git_digest.update(chunk)
        sha = digest.hexdigest()
        if "lfs" in entry:
            valid = sha == entry["lfs"]["sha256"]
        else:
            valid = git_digest.hexdigest() == entry["blobId"]
        if not valid or (name in SHARDS and sha != SHARDS[name]):
            raise RuntimeError(f"Publisher digest mismatch: {name}")
        files.append({"path": name, "bytes": entry["size"], "sha256": sha,
                      "publisher_verified": True})
        print(f"Verified {name} {sha}", flush=True)
    manifest = {
        "repository": REPO, "revision": REVISION, "model_path": str(MODEL),
        "source": url, "license": "Apache-2.0",
        "license_source": f"https://huggingface.co/{REPO}/blob/{REVISION}/README.md",
        "license_note": "Publisher model card declares Apache-2.0; this revision has no separate LICENSE file.",
        "provisioned_utc": datetime.now(timezone.utc).isoformat(), "files": files,
    }
    (ROOT / "model-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/fixture.py")], check=True)
    for name, interpreter in [("runtime", ROOT / ".venv/bin/python"),
                              ("provisioning", ROOT / ".venv-provision/bin/python")]:
        result = subprocess.run(["uv", "pip", "freeze", "--python", str(interpreter)],
                                capture_output=True, text=True, check=True)
        (evidence / f"{name}-freeze.txt").write_text(result.stdout)
    print("Provisioning verified; no GPU checks or model loading performed.")


if __name__ == "__main__":
    main()
