#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
dest="${VLE_WORKSPACE_DIR:-/workspace}/answer.json"
mkdir -p "$(dirname -- "$dest")"
cp "$here/oracle_answer.json" "$dest"
