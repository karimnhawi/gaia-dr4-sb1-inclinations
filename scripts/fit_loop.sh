#!/bin/bash
# Fit completed regions repeatedly while the extraction stream is still running.
cd ~/astro-bh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
while true; do
  .venv/bin/python code/scripts/fit_sweep.py data/epochs_astro data/fits --workers ${1:-14} 2>&1 | grep -v -E "Warning|smed =|xs = "
  if ! pgrep -f "scripts/stream_extrac[t]" > /dev/null; then
    .venv/bin/python code/scripts/fit_sweep.py data/epochs_astro data/fits --workers ${1:-14} 2>&1 | grep -v -E "Warning|smed =|xs = "
    echo ALL_DONE; break
  fi
  sleep 600
done
