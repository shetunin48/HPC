
#!/bin/bash
set -e

module load SpectrumMPI

# rm -rf logs_parallel logs_hybrid logs_gpu

mkdir -p logs_parallel logs_hybrid logs_gpu

R=0.01
K=20
NCORES=20

declare -A NB_64=(  [512]=8  [768]=12 [1024]=16 )

declare -A NB_MPI=( [512]=10 [768]=10 [1024]=10 )

submit_seq() {
    local name="$1" cmd="$2"
    bsub -n $NCORES -W 00:30 -q short -R "span[hosts=1]" \
         -J "$name" -oo "logs_parallel/$name.out" -eo "logs_parallel/$name.err" \
         "for r in 1 2 3; do echo '=== RUN '\$r' ==='; $cmd; done"
}

submit_omp() {
    local name="$1" cmd="$2"
    bsub -n 1 -W 00:30 -q short -R "affinity[core($NCORES)] span[hosts=1]" \
         -J "$name" -oo "logs_parallel/$name.out" -eo "logs_parallel/$name.err" \
         "for r in 1 2 3; do echo '=== RUN '\$r' ==='; $cmd; done"
}

submit_mpi() {
    local name="$1" cmd="$2"
    bsub -n $NCORES -W 00:30 -q short -R "affinity[core(1)] span[hosts=1]" \
         -J "$name" -oo "logs_parallel/$name.out" -eo "logs_parallel/$name.err" \
         "for r in 1 2 3; do echo '=== RUN '\$r' ==='; $cmd; done"
}

submit_hyb() {
    local name="$1" M="$2" N_per="$3" cmd="$4"
    bsub -n $M -W 00:30 -q short -R "affinity[core($N_per)] span[hosts=1]" \
         -J "$name" -oo "logs_hybrid/$name.out" -eo "logs_hybrid/$name.err" \
         "for r in 1 2 3; do echo '=== RUN '\$r' ==='; $cmd; done"
}

submit_gpu() {
    local name="$1" ngpu="$2" cmd="$3"
    bsub -n $NCORES -W 00:30 -q short \
         -R "span[hosts=1]" \
         -gpu "num=$ngpu:mode=exclusive_process" \
         -J "$name" -oo "logs_gpu/$name.out" -eo "logs_gpu/$name.err" \
         "for r in 1 2 3; do echo '=== RUN '\$r' ==='; $cmd; done"
}

for N in 512 768 1024; do
    nb64=${NB_64[$N]}
    nbm=${NB_MPI[$N]}

    submit_seq "seq_n${N}" \
        "./solution_forward -n $N -nb 1 -K $K -L 1 -T $R"

    submit_omp "omp_n${N}" \
        "./solution_openmp -n $N -nb $nb64 -K $K -L 1 -T $R"

    submit_mpi "mpi_n${N}" \
        "mpiexec -np $NCORES ./solution_mpi -n $N -nb $nbm -K $K -L 1 -T $R"

    #submit_hyb "hyb_n${N}_p2_t10" 2 10 \
    #    "mpiexec -np 2 ./solution_mpi_openmp -n $N -nb $nb64 -K $K -L 1 -T $R"

    submit_hyb "hyb_n${N}_p4_t5" 4 5 \
        "mpiexec -np 4 ./solution_mpi_openmp -n $N -nb $nb64 -K $K -L 1 -T $R"

    #submit_hyb "hyb_n${N}_p1_t20" 1 20 \
    #    "mpiexec -np 1 ./solution_mpi_openmp -n $N -nb $nb64 -K $K -L 1 -T $R"

    #if [ "$N" -ne 1024 ]; then
    #    submit_gpu "gpu1_n${N}" 1 \
    #        "mpirun -np 1 ./mpi_cuda -n $N -K $K -L 1 -T $R"
    #fi

    #submit_gpu "gpu2_n${N}" 2 \
    #    "mpirun -np 2 ./mpi_cuda -n $N -K $K -L 1 -T $R"
done