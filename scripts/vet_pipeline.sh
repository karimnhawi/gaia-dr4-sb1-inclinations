#!/bin/bash
# Select candidates from all fitted regions, run the quick velocity check and the brightness-pattern
# check on the ones not yet done, then rank everything. Usage: vet_pipeline.sh <tag>
cd ~/astro-bh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
TAG=${1:-run}
PY=.venv/bin/python
$PY code/scripts/analyze.py data > logs/analyze_$TAG.log 2>&1
$PY - <<PYEOF
import pandas as pd, json, os
a = pd.read_parquet('data/anchored_all.parquet')
sb = a[a.solution_type.isin(['SB1', 'SB1ScanAngleK1', 'SB1ScanAngleK12', 'EclipsingSpectroSB1'])]
g = sb[sb.detected & (sb.frac_multipeak < 0.05) & (sb.plx_snr > 4) & (sb.spec_significance > 8) & ((sb.domega < 30) | (sb.eccentricity < 0.1))]
c = g[(g.m2_floor > 1.4) & (g.ratio_p84 > 0.8) & (g.ratio_p16 < 1.3)].drop_duplicates('source_id')
done = set()
if os.path.exists('data/vet/quick.jsonl'):
    done = {json.loads(l)['source_id'] for l in open('data/vet/quick.jsonl')}
new = [int(x) for x in c.source_id if int(x) not in done]
open('data/vet/ids_all.txt', 'w').write('\n'.join(str(int(x)) for x in c.source_id))
open('data/vet/ids_new_$TAG.txt', 'w').write('\n'.join(str(x) for x in new))
print('SB1 rows', len(sb), 'clean detections', len(g), 'selected', len(c), 'new', len(new), flush=True)
PYEOF
if [ -s data/vet/ids_new_$TAG.txt ]; then
  nice -n 5 $PY code/scripts/photclass.py data data/vet/ids_new_$TAG.txt data/vet/photclass_$TAG.csv > logs/photclass_$TAG.log 2>&1 &
  VET_QUICK=1 nice -n 5 $PY code/scripts/vet.py data $(tr '\n' ' ' < data/vet/ids_new_$TAG.txt) > logs/vetquick_$TAG.log 2>&1
  wait
fi
$PY - <<PYEOF
import pandas as pd, glob
f = [x for x in glob.glob('data/vet/photclass_*.csv') if 'all' not in x and 'test' not in x]
pd.concat([pd.read_csv(x) for x in f], ignore_index=True).drop_duplicates('source_id', keep='last').to_csv('data/vet/photclass_all.csv', index=False)
PYEOF
$PY code/scripts/rank.py data data/vet/ids_all.txt data/vet/quick.jsonl data/vet/photclass_all.csv 2>&1 | grep -v Warning > logs/rank_$TAG.log
echo PIPELINE_DONE $TAG
