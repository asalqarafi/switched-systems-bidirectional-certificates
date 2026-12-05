#!/bin/bash
cd "$(dirname "$0")/.."  # run from the repository root; set PY to a Python with the requirements
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python3}
run(){ ( ulimit -v 4000000; nohup nice -n 19 $PY code/mono_search.py "$@" > out/log_$1_$2_$3_$4.txt 2>&1 & echo $! >> out/pids.txt ) ; }
rm -f out/test.jsonl
run 2 1 int3 101 1500 out/s_2_1_int3_101.jsonl
run 2 2 int2 102 1500 out/s_2_2_int2_102.jsonl
run 2 2 rat 103 1500 out/s_2_2_rat_103.jsonl
run 2 3 int1 104 1500 out/s_2_3_int1_104.jsonl
run 3 1 int2 201 600 out/s_3_1_int2_201.jsonl 1,2,3,4
run 3 1 int1 202 600 out/s_3_1_int1_202.jsonl 1,2,3,4
run 3 2 int1 203 600 out/s_3_2_int1_203.jsonl 1,2,3,4
run 3 2 sparse 204 600 out/s_3_2_sparse_204.jsonl 1,2,3,4
run 3 1 rat 205 600 out/s_3_1_rat_205.jsonl 1,2,3,4
run 3 1 int2 206 150 out/s_3_1_int2_206.jsonl 1,2,3,6
