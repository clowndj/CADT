#!/bin/bash

# seeds=(17 43 89 131 197)
# alphas=(0.1 0.01 1)

seeds=(17 43 89)
alphas=(0.01 0.1 1)

mkdir -p nohuplogs

for seed in "${seeds[@]}"; do
    for alpha in "${alphas[@]}"; do
        alpha_safe="${alpha//./_}"

        flwr run . \
            --run-config global.seed=$seed \
            --run-config data.alpha=$alpha \
            > "nohuplogs/fedavg_seed_${seed}_alpha_${alpha_safe}.log" 2>&1
    done
done