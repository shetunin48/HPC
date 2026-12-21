#!/bin/bash

g++ -O2 -std=c++11 -fopenmp solution_openmp.cpp -o solution_openmp
g++ -O2 -std=c++11 solution_forward.cpp -o solution_forward

mkdir -p logs_k20r5

declare -A TS=([128]="0.02 0.05 0.08" [256]="0.01 0.02 0.04" [512]="0.005 0.01 0.02")
declare -A NBS=([1]="1 2 4" [4]="2 4 8" [8]="4 8 16" [16]="4 8 16" [32]="4 8 16")

submit() {
    bsub -n "$2" -W 00:30 -q short -R "span[hosts=1]" -J "$1" \
        -oo "logs_k20r5/$1.out" -eo "logs_k20r5/$1.err" \
        "$3 > /dev/null; for r in 1 2 3 4 5; do echo RUN \$r; $3; done"
}

for L in 1 pi; do
    LV=$L
    [ $L = pi ] && LV=3.141592653589793
    for n in 128 256 512; do
        for R in ${TS[$n]}; do
            TV=$(awk -v l=$LV -v r=$R 'BEGIN{printf "%.10g", l*r}')
            TN=$(awk -v l=$LV -v r=$R 'BEGIN{printf "%.6g", l*r}')
            submit fwd_k20_n${n}_L${L}_T$TN 1 "./solution_forward -n $n -nb 1 -K 20 -L $LV -T $TV -threads 1"
            for t in 1 4 8 16 32; do
                for nb in ${NBS[$t]}; do
                    submit omp_k20_t${t}_n${n}_L${L}_nb${nb}_T$TN $((t / 8 + 1)) "./solution_openmp -n $n -nb $nb -K 20 -L $LV -T $TV -threads $t"
                done
            done
        done
    done
done