"""Check dependencies, preserving one verified upstream ARM64 wheel-tag defect."""
from importlib.metadata import distribution
import json
from pathlib import Path
import platform
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
result = subprocess.run(["uv", "pip", "check", "--python", sys.executable], capture_output=True, text=True)
output = result.stdout + result.stderr
print(output, end="")
record = {"uv_exit_code": result.returncode, "uv_output": output, "status": "passed"}
if result.returncode:
    # Do not suppress additional or changed diagnostics. This is not a package patch.
    expected = "Found 1 incompatibility\nThe package `nvidia-cusparselt-cu13` was built for a different platform"
    if "Found" not in output or output[output.index("Found"):].strip() != expected:
        sys.exit(result.returncode)
    dist = distribution("nvidia-cusparselt-cu13")
    wheel = dist.read_text("WHEEL")
    library = Path(dist.locate_file("nvidia/cusparselt/lib/libcusparseLt.so.0"))
    with library.open("rb") as handle:
        header = handle.read(20)
    valid = (platform.machine() == "aarch64" and dist.version == "0.8.0"
             and "Tag: py3-none-manylinux2014_sbsa" in wheel
             and header[:6] == b"\x7fELF\x02\x01"
             and struct.unpack("<H", header[18:20])[0] == 183)
    if not valid:
        raise RuntimeError("The cuSPARSELt metadata warning does not match the verified ARM64 case")
    record.update(status="passed_with_upstream_metadata_warning", package="nvidia-cusparselt-cu13==0.8.0",
                  wheel_metadata=wheel, library=str(library), elf_machine="AArch64 (183)",
                  note="Vendor wheel unchanged. ARM64 ELF verified; actual GPU compatibility remains a separate smoke check.")
    print("Accepted only the verified cuSPARSELt 0.8.0 SBSA metadata warning; vendor files unchanged.")
(ROOT / "evidence").mkdir(exist_ok=True)
(ROOT / "evidence/environment-check.json").write_text(json.dumps(record, indent=2) + "\n")
