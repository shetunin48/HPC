
#!/bin/bash

module load mpi/mpich/4.3.0


THR=2

echo "Компиляция..."
mpicxx -O2 -std=c++11 -fopenmp solution_mpiopenmp.cpp -o solution_mpiopenmp

if [ ! -f "./solution_mpiopenmp" ]; then
    echo "ОШИБКА: solution_mpiopenmp не собрался!"
    exit 1
fi

mkdir -p logs_perf_mpiopenmp

declare -A TS=([128]="0.02 0.05 0.08" [256]="0.01 0.02 0.04" [512]="0.005 0.01 0.02")
declare -A NBS=([1]="1" [4]="2" [8]="2" [16]="4" [32]="4")

submit_mpiomp() {
    local name=$1
    local nprocs=$2
    local cmd=$3

    local nodes=2

    sbatch -p high --nodes=$nodes --ntasks=$nprocs --cpus-per-task=$THR \
        -t 00:10:00 -J "$name" \
        -o "logs_perf_mpiopenmp/$name.out" -e "logs_perf_mpiopenmp/$name.err" \
        --wrap "export OMP_NUM_THREADS=$THR; \
                export OMP_PROC_BIND=close; \
                export OMP_PLACES=cores; \
                for r in 1 2 3 4 5; do echo '=== RUN '\$r' ==='; mpiexec $cmd; done"
}

echo "Отправка MPI+OpenMP (2 потока на ранг) задач..."

for L in 1 pi; do
    LV=$L
    [ "$L" = "pi" ] && LV=3.141592653589793

    for N in 128 256 512; do
        for R in ${TS[$N]}; do
            TV=$(awk -v l=$LV -v r=$R 'BEGIN{printf "%.10g", l*r}')
            TN=$(awk -v l=$LV -v r=$R 'BEGIN{printf "%.6g",  l*r}')

            for NP in 1 4 8 16 32; do
                NB=${NBS[$NP]}
                submit_mpiomp \
                    "mpi_omp_n${N}_p${NP}_L${L}_T${TN}_nb${NB}" \
                    $NP \
                    "./solution_mpiopenmp -n $N -nb $NB -K 20 -L $LV -T $TV"
            done
        done
    done
done