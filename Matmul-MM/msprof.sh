set -e
export LD_LIBRARY_PATH=$(pwd)/out/lib:$(pwd)/out/lib64:${_ASCEND_INSTALL_PATH}/lib64:$LD_LIBRARY_PATH

msprof op --application="./ascendc_kernels_bbit" --output="log"

# msprof --application="./ascendc_kernels_bbit" \
#        --output="log" \
#        --ascendcl=on \
#        --model-execution=on \
#        --runtime-api=on \
#        --task-time=on \
#        --hccl=on \
#        --aicpu=on \
#        --aic-freq=100 \
#        --aic-mode=sample-based \
#        --aic-metrics=PipeUtilization \
#        --host-sys=cpu,mem \
#        --sys-hardware-mem=on \
#        --sys-hardware-mem-freq=100 \
#        --sys-cpu-profiling=on \
#        --sys-cpu-freq=50 \
#        --sys-profiling=on \
#        --sys-sampling-freq=10 \
#        --sys-interconnection-profiling=on \
#        --sys-interconnection-freq=50 \
#        --dvpp-profiling=on \
#        --dvpp-freq=100 \
#        --l2=on \
#        --ai-core=on
