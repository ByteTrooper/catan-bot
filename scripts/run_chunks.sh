#!/bin/bash
# Run arena.py in foreground chunks until the bash call's wall budget is nearly spent.
# Each chunk is a fresh process (catanatron import ~5s), so chunks are >=15s and the
# timeout leaves room for startup: a killed chunk loses the games in flight.
# usage: run_chunks.sh <budget-seconds> <arena args...>
set -u
budget=$1; shift
end=$((SECONDS + budget))
while : ; do
  left=$((end - SECONDS))
  chunk=$((left - 20))
  [ $chunk -gt 45 ] && chunk=45
  [ $chunk -lt 15 ] && break
  PYTHONHASHSEED=0 timeout $((chunk + 14)) python3 /workspace/catan-bot/scripts/arena.py --chunk-seconds $chunk "$@" 2>&1 | tail -1
done
