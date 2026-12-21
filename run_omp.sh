#!/bin/bash

# Компиляция (на управляющей ноде)
echo "Компиляция программ..."
g++ -O2 -std=c++11 -fopenmp solution_openmp.cpp -o solution_openmp
g++ -O2 -std=c++11 solution_forward.cpp -o solution_forward

if [ ! -f "./solution_openmp" ] || [ ! -f "./solution_forward" ]; then
    echo "ОШИБКА: Файлы не скомпилировались!"
    exit 1
fi

mkdir -p logs_k20r5

declare -A TS=([128]="0.02 0.05 0.08" [256]="0.01 0.02 0.04" [512]="0.005 0.01 0.02")
declare -A NBS=([1]="1 2 4" [4]="2 4 8" [8]="4 8 16" [16]="4 8 16" [32]="4 8 16")

# Последовательная версия
submit_serial() {
    local name=$1
    local cmd=$2
    sbatch -p high --ntasks=1 --cpus-per-task=1 -t 00:15:00 -J "$name" \
        -o "logs_k20r5/$name.out" -e "logs_k20r5/$name.err" \
        --wrap "$cmd > /dev/null; for r in 1 2 3 4 5; do echo '=== RUN '\$r' ==='; $cmd; done"
}

# OpenMP-версия: потоки выделяем через --cpus-per-task
submit_omp() {
    local name=$1
    local threads=$2
    local cmd=$3
    sbatch -p high --nodes=1 --ntasks=1 --cpus-per-task=$threads -t 00:15:00 -J "$name" \
        -o "logs_k20r5/$name.out" -e "logs_k20r5/$name.err" \
        --wrap "$cmd > /dev/null; for r in 1 2 3 4 5; do echo '=== RUN '\$r' ==='; $cmd; done"
}

echo "Отправка задач в очередь..."

for L in 1 pi; do
    LV=$L
    [ "$L" = "pi" ] && LV=3.141592653589793
    for n in 128 256 512; do
        for R in ${TS[$n]}; do
            TV=$(awk -v l=$LV -v r=$R 'BEGIN{printf "%.10g", l*r}')
            TN=$(awk -v l=$LV -v r=$R 'BEGIN{printf "%.6g", l*r}')

            submit_serial "fwd_k20_n${n}_L${L}_T$TN" \
                "./solution_forward -n $n -nb 1 -K 20 -L $LV -T $TV -threads 1"

            for t in 1 4 8 16 32; do
                for nb in ${NBS[$t]}; do
                    submit_omp "omp_k20_t${t}_n${n}_L${L}_nb${nb}_T$TN" $t \
                        "./solution_openmp -n $n -nb $nb -K 20 -L $LV -T $TV -threads $t"
                done
            done
        done
    done
done
