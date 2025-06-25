#!/bin/bash
export ASCEND_GLOBAL_LOG_LEVEL=0
export ASCEND_SLOG_PRINT_TO_STDOUT=0

# 检查参数
if [ $# -ne 2 ]; then
    echo "Usage: $0 <localDev> <remoteDev>"
    exit 1
fi

LOCAL_DEV=$1
REMOTE_DEV=$2

# 获取当前目录的绝对路径
CURRENT_DIR=$(pwd)

# 设置环境变量
if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    if [ -d "$HOME/Ascend/ascend-toolkit/latest" ]; then
        _ASCEND_INSTALL_PATH=$HOME/Ascend/ascend-toolkit/latest
    else
        _ASCEND_INSTALL_PATH=/usr/local/Ascend/ascend-toolkit/latest
    fi
fi

# 设置环境变量
source $_ASCEND_INSTALL_PATH/bin/setenv.bash

# 清理之前的构建
rm -rf build

# 创建build目录并编译
mkdir -p build
cd build
cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON ..
make -j

# 显示编译后的可执行文件
echo "Checking executable:"
ls -l main_mpi

# 显示环境变量
echo "Environment variables:"
echo "PATH=$PATH"
echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
echo "ASCEND_TOOLKIT_HOME=$ASCEND_TOOLKIT_HOME"

# 确保所有节点都能访问可执行文件和环境变量
echo "Copying executable and environment to remote nodes..."
for host in $(cat ../hostfile | grep -v $(hostname)); do
    # 创建远程目录
    ssh "$host" "mkdir -p $CURRENT_DIR/build"
    # 复制可执行文件并设置权限
    scp main_mpi "$host:$CURRENT_DIR/build/"
    ssh "$host" "chmod +x $CURRENT_DIR/build/main_mpi"
    # 确保远程节点有相同的环境变量
    ssh "$host" "source $_ASCEND_INSTALL_PATH/bin/setenv.bash"
done

# 创建日志目录
mkdir -p "$CURRENT_DIR/log"

# 运行MPI程序
echo "Running MPI program..."
cd "$CURRENT_DIR/build"
# mpirun -n 2 \
#     -hostfile ../hostfile \
#     --map-by node \
#     -x PATH \
#     -x LD_LIBRARY_PATH \
#     -x ASCEND_TOOLKIT_HOME \
#     -x ASCEND_OPP_PATH \
#     -x ASCEND_AICPU_PATH \
#     -x PYTHONPATH \
#     -x ASCEND_INSTALL_PATH \
#     -x ASCEND_HOME_PATH \
#     "$CURRENT_DIR/build/main_mpi" $LOCAL_DEV $REMOTE_DEV 2>&1 | tee "$CURRENT_DIR/log/mpi_data_copy.log"

# mpirun -n 2 "$CURRENT_DIR/build/main_mpi" $LOCAL_DEV $REMOTE_DEV 2>&1 | tee "$CURRENT_DIR/log/mpi_data_copy.log"

mpirun -n 2 \
    -hostfile ../hostfile \
    "$CURRENT_DIR/build/main_mpi" $LOCAL_DEV $REMOTE_DEV 2>&1 | tee "$CURRENT_DIR/log/mpi_data_copy.log"

# 添加执行权限
chmod +x "$CURRENT_DIR/run_mpi.sh" 