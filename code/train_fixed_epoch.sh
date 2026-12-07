#!/bin/bash
# Step 20a: fixed-epoch training of the networks used by the proposed model and its ablations
# (3 variants x 3 endpoints x 5 CV folds x 3 seeds = 135 networks; final epoch kept, weights saved to work/weights).
cd "$(dirname "$0")"
for v in m6_whole_ctx m5_prim_ctx m2_masked m2u_masked c_mask3d; do for s in 1 2 3; do for t in DM LR OS; do for f in 1 2 3 4 5; do
  echo "--variant $v --task $t --design cv --fold $f --seed $s --loss bce --select last"
done; done; done; done | xargs -P 2 -I{} sh -c 'python train.py {} 2>&1 | grep -E "test|Error" | grep -vi warn' >> ../work/train_fixed.log
# leave-one-centre-out (revision 5): 3D whole-disease and masks-only networks, seeds 1-3, fixed 80 epochs
for v in m6_whole_ctx c_mask3d; do for s in 1 2 3; do for t in DM LR OS; do for f in 1 2 3 4; do
  echo "--variant $v --task $t --design loco --fold $f --seed $s --loss bce --select last"; done; done; done; done | xargs -P 2 -I{} sh -c 'python train.py {}'
