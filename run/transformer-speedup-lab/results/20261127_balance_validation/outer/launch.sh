#!/usr/bin/env bash
set -eu -o pipefail
OUT=$(cd "$(dirname "$0")" && pwd)
exec 9>"$OUT/.runner.lock"
flock -n 9 || exit 0
if test -f "$OUT/state" && grep -qx 'exit=0' "$OUT/state"; then exit 0; fi
cd "$OUT/../../../../.."
export CUDA_VISIBLE_DEVICES="" UV_THREADPOOL_SIZE=1
printf 'starting\n' > "$OUT/state"
trap 'rc=$?; printf "exit=%s\n" "$rc" >> "$OUT/state"' EXIT
nice -n 19 taskset -c 8 node "$OUT/simulate_outer.mjs" > "$OUT/launcher.log" 2>&1
