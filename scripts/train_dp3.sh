#!/usr/bin/bash

task=(stack_d1 threading_d2 coffee_d2 hammer_cleanup_d1 nut_assembly_d0 stack_three_d1 square_d2 mug_cleanup_d1)
n_runs=${#task[@]}
cd ..

n_demo=100
seed=7
g=2
# ours
for ((i=0; i<n_runs; i++));
do
  echo "Starting training ${task[$i]} on GPU ${g}."

  python train.py --config-name=dp3 \
    task_name=${task[$i]} \
    training.device=cuda:${g} \
    n_demo=${n_demo} \
    training.seed=${seed} \
    logging.project=DP3_MimicGen \
    logging.name=$(date '+%m%d_%H%M')_dp3_${task[$i]}_${n_demo}_${seed} \
    > ./logs/$(date '+%m%d%H%M')_dp3_${task[$i]}_train.txt 2>&1

  echo "Finished training ${task[$i]}."
done