#!/bin/bash
source ~/anaconda3/etc/profile.d/conda.sh && conda activate hnc3d
cd "$(dirname "$0")"
for ph in A B C D E; do
  python make_jobs.py $ph > ../work/jobs_$ph.txt
  echo "PHASE $ph start $(date +%T) jobs $(wc -l < ../work/jobs_$ph.txt)"
  cat ../work/jobs_$ph.txt | xargs -P $([ $ph = A ] && echo 2 || echo 1) -I{} sh -c 'python train.py {} 2>&1 | grep -E "test|Error|Traceback|error" | grep -vi warn' >> ../work/train_$ph.log
  echo "PHASE $ph done $(date +%T)"
done
echo ALLDONE
