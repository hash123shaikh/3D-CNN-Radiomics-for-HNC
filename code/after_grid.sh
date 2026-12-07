#!/bin/bash
source ~/anaconda3/etc/profile.d/conda.sh && conda activate hnc3d
cd "$(dirname "$0")"
until grep -q ALLDONE ../work/run_all.log; do sleep 30; done
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python fm_features.py dino > ../work/dino.log 2>&1
python fm_models.py >> ../work/dino.log 2>&1
python evaluate.py > ../work/eval.log 2>&1
echo AFTERDONE >> ../work/dino.log
