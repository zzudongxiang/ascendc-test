#include <iostream>
#include <random>
#include <mpi.h>
#include <unistd.h>
#include "acl/acl.h"
#include "common.h"

uint32_t LOCAL_DEV;
uint32_t REMOTE_DEV;

extern void data_copy_kernel_do(uint32_t blockDim, void *stream, void *hbmAddr, uint32_t dataSize);

// 用于MPI传递的HBM指针结构体
struct HBMPointerInfo {
    uint64_t addr;  // HBM内存地址
    uint32_t size;  // 内存大小
};

aclError run_iter(float *execTime, uint32_t blockDim, void *stream, uint32_t dataSize, int rank) {
    void *hbmMem = nullptr;
    float duration = 0;
    uint32_t totalDataSize;
    aclrtEvent startEvent, stopEvent;
    totalDataSize = dataSize * REPEAT_COUNT;
    HBMPointerInfo remoteHBMInfo = {0, 0};

    if (rank == 1) {
        // remote进程负责申请HBM内存
        ACLRT(aclrtSetDevice(REMOTE_DEV));
        ACLRT(aclrtMalloc(&hbmMem, totalDataSize, ACL_MEM_MALLOC_HUGE_FIRST));
        if (hbmMem == nullptr) {
            std::cerr << "Failed to allocate remote HBM memory" << std::endl;
            return ACL_ERROR_BAD_ALLOC;
        }
        
        // 将HBM指针信息打包
        remoteHBMInfo.addr = reinterpret_cast<uint64_t>(hbmMem);
        remoteHBMInfo.size = totalDataSize;
        
        // 发送HBM指针信息给主进程
        MPI_Send(&remoteHBMInfo, sizeof(HBMPointerInfo), MPI_BYTE, 0, 0, MPI_COMM_WORLD);
    } else if (rank == 0) {
        ACLRT(aclrtSetDevice(LOCAL_DEV));
        // 主进程接收remote HBM指针信息
        MPI_Recv(&remoteHBMInfo, sizeof(HBMPointerInfo), MPI_BYTE, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        hbmMem = reinterpret_cast<void*>(remoteHBMInfo.addr);

        // 创建事件用于性能测试
        ACLRT(aclrtCreateEvent(&startEvent));
        ACLRT(aclrtCreateEvent(&stopEvent));

        // 开始性能测试
        ACLRT(aclrtRecordEvent(startEvent, stream));
        data_copy_kernel_do(BLOCK_DIM, stream, hbmMem, dataSize);
        ACLRT(aclrtRecordEvent(stopEvent, stream));
        ACLRT(aclrtSynchronizeStream(stream));

        // 计算测试耗时
        ACLRT(aclrtEventElapsedTime(&duration, startEvent, stopEvent));
        *execTime += duration * 1e6; // ns

        // 释放事件和本地内存
        ACLRT(aclrtDestroyEvent(startEvent));
        ACLRT(aclrtDestroyEvent(stopEvent));
    }

    // 同步所有进程
    MPI_Barrier(MPI_COMM_WORLD);

    return ACL_SUCCESS;
}

int main(int argc, char *argv[]) {
    int rank, size;
    char hostname[256];
    
    // 初始化MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    gethostname(hostname, sizeof(hostname));

    if (size != 2) {
        if (rank == 0) {
            std::cout << "This program requires exactly 2 MPI processes" << std::endl;
        }
        MPI_Finalize();
        return 1;
    }

    // 检查参数
    if (argc != 3) {
        if (rank == 0) {
            std::cout << "Usage: " << argv[0] << " <localDev> <remoteDev>" << std::endl;
        }
        MPI_Finalize();
        return 1;
    }

    // 打印进程分布信息
    std::cout << "Process " << rank << " running on host " << hostname 
              << " (using " << (rank == 0 ? "local" : "remote") << " device)" << std::endl;

    // 初始化ACL
    ACLRT(aclInit(nullptr));
    
    LOCAL_DEV = atoi(argv[1]);
    REMOTE_DEV = atoi(argv[2]);

    // 创建stream
    aclrtStream stream;
    ACLRT(aclrtSetDevice(rank == 0 ? LOCAL_DEV : REMOTE_DEV));
    ACLRT(aclrtCreateStream(&stream));

    // 使能设备间访问
    // if (rank == 0) {
    //     int32_t canAccessPeer = 0;
    //     ACLRT(aclrtDeviceCanAccessPeer(&canAccessPeer, LOCAL_DEV, REMOTE_DEV));
    //     ACLRT(aclrtSetDevice(LOCAL_DEV));
    //     ACLRT(aclrtDeviceEnablePeerAccess(REMOTE_DEV, 0));
    //     std::cout << "Device " << LOCAL_DEV << " can access device " << REMOTE_DEV 
    //               << ": " << (canAccessPeer ? "Yes" : "No") << std::endl;
    // }else {
    //     ACLRT(aclrtSetDevice(REMOTE_DEV));
    //     ACLRT(aclrtDeviceEnablePeerAccess(LOCAL_DEV, 0));
    // }

    // 主循环测试
    if (rank == 0) {
        std::cout << "DataSize(byte),ExecTime(ns),Bandwidth(GB/s)" << std::endl;
    }

    for (uint32_t dataSize = DATA_SIZE_BEGIN; dataSize <= DATA_SIZE_END; dataSize *= 2) {
        float tmpTime = 0;
        // 预热迭代
        for (uint32_t iter = 0; iter < WARMUP_ITER; iter++) {
            ACLRT(run_iter(&tmpTime, BLOCK_DIM, stream, dataSize, rank));
        }
        ACLRT(aclrtSynchronizeStream(stream));

        float totalExecTime = 0;
        // 正式测试迭代
        for (uint32_t iter = 0; iter < TEST_ITER; iter++) {
            ACLRT(run_iter(&totalExecTime, BLOCK_DIM, stream, dataSize, rank));
        }
        ACLRT(aclrtSynchronizeStream(stream));

        if (rank == 0) {
            double time_us = (double)totalExecTime / TEST_ITER / REPEAT_COUNT;
            double datasize_gb = (double)dataSize / GB;
            std::cout << dataSize << "," << time_us << "," << datasize_gb / (time_us * 1e-9) * BLOCK_DIM << std::endl;
        }
    }

    // 清理资源
    ACLRT(aclrtDestroyStream(stream));
    ACLRT(aclrtResetDevice(rank == 0 ? LOCAL_DEV : REMOTE_DEV));
    
    if (rank == 0) {
        ACLRT(aclFinalize());
    }

    MPI_Finalize();
    return 0;
} 