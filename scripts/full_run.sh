#!/usr/bin/env bash
# Full run (RUNBOOK step 10): system phase, then judge phase. Each phase is run a second time to
# retry any failed calls (finished records are skipped, cached calls are replayed).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for phase in system judge; do
  for attempt in 1 2; do
    echo "[$(date '+%a %H:%M')] phase $phase, attempt $attempt"
    $PY -u -m eval.run --phase "$phase" || echo "[$(date '+%a %H:%M')] phase $phase exited with $?"
  done
  echo "[$(date '+%a %H:%M')] ${phase^^}_PHASE_DONE"
done
for f in results/runs/*.jsonl; do echo "$f $(grep -c . "$f")"; done
echo "[$(date '+%a %H:%M')] FULL_RUN_DONE"
