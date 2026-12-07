#!/bin/bash
# Train every network of the grid (phases A-E and U, see make_jobs.py). Run from an environment with the
# packages of environment.yml. Phase A (2D) runs two jobs in parallel, the others one at a time (GPU memory).
cd "$(dirname "$0")"
mkdir -p ../work
for ph in A B C D E U; do
  python make_jobs.py $ph > ../work/jobs_$ph.txt
  echo "PHASE $ph start $(date +%T) jobs $(wc -l < ../work/jobs_$ph.txt)"
  cat ../work/jobs_$ph.txt | xargs -P $([ $ph = A ] && echo 2 || echo 1) -I{} sh -c 'python train.py {} 2>&1 | grep -E "test|Error|Traceback|error" | grep -vi warn' >> ../work/train_$ph.log
  echo "PHASE $ph done $(date +%T)"
done
echo ALLDONE
