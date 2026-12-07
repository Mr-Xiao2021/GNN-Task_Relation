#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -B "$script_dir/mixed_threshold/run_queue.py" --launch --tasks cora_link wn18rr pubmed_link pubmed_node arxiv "$@"
