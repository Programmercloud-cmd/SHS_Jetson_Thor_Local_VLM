#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export UV_CACHE_DIR="$ROOT/.cache/uv"
export UV_LINK_MODE=copy
export UV_HTTP_TIMEOUT=180
export UV_CONCURRENT_DOWNLOADS=2
export UV_HTTP_RETRIES=5
[[ -x .venv/bin/python ]] || uv venv --python /usr/bin/python3.12 .venv
[[ -x .venv-provision/bin/python ]] || uv venv --python /usr/bin/python3.12 .venv-provision
for spec in requirements provisioning; do
    if [[ ! -f "$spec.lock" ]]; then
        uv pip compile "$spec.in" --python /usr/bin/python3.12 --generate-hashes --output-file "$spec.lock" --quiet
    fi
done
uv pip sync --python .venv/bin/python --require-hashes requirements.lock
uv pip sync --python .venv-provision/bin/python --require-hashes provisioning.lock
.venv/bin/python scripts/check_environment.py
uv pip check --python .venv-provision/bin/python
