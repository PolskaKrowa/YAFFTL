#!/bin/sh
# usage: ./run_perf.sh [max_log2] [sec_per_case]   (results in perf_out/)
set -e
g++ -std=c++17 -O3 -march=native -g -fno-omit-frame-pointer -pthread bench.cpp -o bench
mkdir -p perf_out
./bench check
for s in sweep cache unaligned denormal api conv threads twiddle plan modconv mul multhreads setup; do
    perf stat -d -o perf_out/$s.stat ./bench $s "${1:-22}" "${2:-0.5}" | tee perf_out/$s.txt
    perf record -g -o perf_out/$s.data ./bench $s "${1:-22}" "${2:-0.5}" >/dev/null
    perf report -i perf_out/$s.data --no-children > perf_out/$s.report
done