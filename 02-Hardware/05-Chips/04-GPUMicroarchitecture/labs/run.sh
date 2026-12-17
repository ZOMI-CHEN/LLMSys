#!/bin/sh
# Run in labs/ on Linux with CUDA Toolkit and a compatible GPU.
# SM=90 sh run.sh    or    SM=80 COMPILE_ONLY=1 sh run.sh
set -eu
cd "$(dirname "$0")"
sm=${SM:-80}
nvcc --version
nvcc -std=c++17 -O3 -lineinfo -arch=sm_"$sm" -Xptxas=-v -cubin bench.cu -o bench.cubin
nvcc -std=c++17 -O3 -arch=sm_"$sm" -ptx bench.cu -o bench.ptx
cuobjdump --dump-sass bench.cubin >bench.sass
nvdisasm -g bench.cubin >bench.lines
grep -E 'FFMA|HMMA|LDSM|LDG|STG' bench.sass | head -40
if [ "${COMPILE_ONLY:-0}" = 0 ]; then
  nvcc -std=c++17 -O3 -lineinfo -arch=sm_"$sm" bench.cu -o bench
  cuobjdump --dump-sass bench >executable.sass
  ./bench >measurements.csv
fi
