#!/bin/bash

# Загружаем MPI
module load mpi/mpich/4.3.0

echo "Компиляция программ..."
mpicxx -O2 -std=c++11 mpi.cpp -o solution_mpi
g++ -O2 -std=c++11 mpi.cpp -o solution_forward

# Проверяем, что файлы создались
if [ ! -f "./solution_mpi" ] || [ ! -f "./solution_forward" ]; then
    echo "ОШИБКА: Файлы не скомпилировались! Проверьте код на наличие ошибок."
    exit 1
fi

mkdir -p logs_perf

# Ассоциативные массивы с параметрами T
declare -A TS=([128]="0.02 0.05 0.08" [256]="0.01 0.02 0.04" [512]="0.005 0.01 0.02")
# Разбиение на блоки для MPI
declare -A NBS=([1]="1" [4]="2" [8]="2" [16]="4" [32]="4")

submit() {
    local name=$1
    local nprocs=$2
    local cmd=$3

    sbatch -p high --nodes=2 --ntasks=$nprocs -t 00:10:00 -J "$name" \
        -o "logs_perf_mpi/$name.out" -e "logs_perf_mpi/$name.err" \
        --wrap "for r in 1 2 3 4 5; do echo '=== RUN '\$r' ==='; mpiexec $cmd; done"
}

echo "Отправка задач в очередь..."

# Перебор L (1 и pi)
for L in 1 pi; do
    LV=$L
    [ "$L" = "pi" ] && LV=3.141592653589793

    # Перебор сеток
    for N in 128 256 512; do

        for R in ${TS[$N]}; do
            TV=$(awk -v l=$LV -v r=$R 'BEGIN{printf "%.10g", l*r}')
            TN=$(awk -v l=$LV -v r=$R 'BEGIN{printf "%.6g", l*r}')

            # 1. Последовательная версия (1 процесс)
            submit "fwd_n${N}_L${L}_T${TN}" 1 "./solution_forward -n $N -nb 1 -K 20 -L $LV -T $TV"

            # 2. MPI версия (1, 4, 8, 16, 32 процессов)
            for NP in 1 4 8 16 32; do
                NB=${NBS[$NP]}
                submit "mpi_n${N}_p${NP}_L${L}_T${TN}_nb${NB}" $NP "./solution_mpi -n $N -nb $NB -K 20 -L $LV -T $TV"
            done
        done
    done
done