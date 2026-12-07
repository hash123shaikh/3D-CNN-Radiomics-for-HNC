#!/bin/bash
source ~/anaconda3/etc/profile.d/conda.sh && conda activate hnc3d
cd "$(dirname "$0")"
until grep -q ALLDONE ../work/run_all.log; do sleep 30; done
for ph in A B C D E U; do
  cat ../work/jobs_$ph.txt | xargs -P 1 -I{} sh -c 'python train.py {} 2>&1 | grep -E "test|Error" | grep -vi warn' >> ../work/retry.log
done
echo RETRYDONE >> ../work/retry.log
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python fm_features.py dino > ../work/dino.log 2>&1
python fm_models.py >> ../work/dino.log 2>&1
python evaluate.py > ../work/eval.log 2>&1
echo AFTERDONE >> ../work/dino.log
