#!/bin/bash
CURRENT_DIR=$(
    cd $(dirname ${BASH_SOURCE:-$0})
    pwd
)

export ASCEND_SLOG_PRINT_TO_STDOUT=0 # 0: OFF, 1: ON
export ASCEND_GLOBAL_LOG_LEVEL=0 # 0: DEBUG, 1: INFO, 2: WARNING, 3: ERROR, 4: NULL

rm -f ascendc_kernels_bbit
cp ./out/bin/ascendc_kernels_bbit ./
rm -rf input output
mkdir -p input output
python3 scripts/gen_data.py

mkdir -p log
export LD_LIBRARY_PATH=$(pwd)/out/lib:$(pwd)/out/lib64:${_ASCEND_INSTALL_PATH}/lib64:$LD_LIBRARY_PATH
./ascendc_kernels_bbit | tee log/ascendc_kernels_bbit.log

iter=0
while true; do
    if [ ! -f "output/test/output_$iter.bin" ]; then
        break
    fi
    python3 scripts/verify_result.py output/test/output_$iter.bin output/test/golden_$iter.bin
    iter=$((iter + 1))
done
