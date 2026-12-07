#!/bin/bash
source ~/anaconda3/etc/profile.d/conda.sh && conda activate hnc3d
cd "$(dirname "$0")"
until grep -q AFTERDONE ../work/dino.log 2>/dev/null; do sleep 60; done
python occlusion3d.py > ../work/occlusion3d.log 2>&1
echo OCCLDONE >> ../work/occlusion3d.log
