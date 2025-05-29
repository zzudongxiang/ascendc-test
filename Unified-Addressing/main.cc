#include <iostream>
#include <random>
#include "acl/acl.h"
#include "common.h"


uint32_t LOCAL_DEV;
uint32_t REMOTE_DEV;
uint32_t USE_LOCAL_HBM;

extern void data_copy_kernel_do(uint32_t blockDim, void *stream, void *hbmAddr, uint32_t dataSize);

aclError run_iter(float *execTime, uint32_t blockDim, void *stream, uint32_t dataSize) {
    // 创建相关的资源
    void *localDDR;
    void *localHBM;
    void *remoteHBM;
    float duration = 0;
    uint32_t totalDataSize;
    aclrtEvent startEvent, stopEvent;
    totalDataSize = dataSize * REPEAT_COUNT;

    ACLRT(aclrtSetDevice(LOCAL_DEV));
    ACLRT(aclrtCreateEvent(&stopEvent));
    ACLRT(aclrtCreateEvent(&startEvent));

    // 申请相关的内存资源，并使用随机值对申请的空间进行初始化，防止命中L2缓存导致测试结果异常
    ACLRT(aclrtSetDevice(LOCAL_DEV));
    ACLRT(aclrtMallocHost(&localDDR, totalDataSize));
    ACLRT(aclrtMalloc(&localHBM, totalDataSize, ACL_MEM_MALLOC_HUGE_FIRST));
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<> dis(0, 255);
    for (uint32_t i = 0; i < totalDataSize; i++) {
        ((uint8_t *)localDDR)[i] = dis(gen);
    }
    ACLRT(aclrtMemcpy(localHBM, totalDataSize, localDDR, totalDataSize, ACL_MEMCPY_HOST_TO_DEVICE));
    ACLRT(aclrtSetDevice(REMOTE_DEV));
    ACLRT(aclrtMalloc(&remoteHBM, totalDataSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ACLRT(aclrtMemcpy(remoteHBM, totalDataSize, localDDR, totalDataSize, ACL_MEMCPY_HOST_TO_DEVICE));
    if (localDDR == nullptr || localHBM == nullptr || remoteHBM == nullptr) {
        std::cout << "localDDR: " << localDDR << ", localHBM: " << localHBM << ", remoteHBM: " << remoteHBM << std::endl;
        ACLRT(aclrtFree(remoteHBM));
        ACLRT(aclrtFree(localHBM));
        ACLRT(aclrtFreeHost(localDDR));
        return ACL_ERROR_OP_LOAD_FAILED;
    }

    // 开始计时并调用核函数
    ACLRT(aclrtSetDevice(LOCAL_DEV));

    // 先执行一次，清除一下缓存
    data_copy_kernel_do(BLOCK_DIM, stream, USE_LOCAL_HBM ? localHBM : remoteHBM, dataSize);

    ACLRT(aclrtRecordEvent(startEvent, stream));
    data_copy_kernel_do(BLOCK_DIM, stream, USE_LOCAL_HBM ? localHBM : remoteHBM, dataSize);
    ACLRT(aclrtRecordEvent(stopEvent, stream));
    ACLRT(aclrtSynchronizeStream(stream));

    // 计算测试的耗时
    ACLRT(aclrtEventElapsedTime(&duration, startEvent, stopEvent));
    *execTime += duration * 1e6; // ns

    // 销毁资源
    ACLRT(aclrtFreeHost(localDDR));
    ACLRT(aclrtFree(remoteHBM));
    ACLRT(aclrtFree(localHBM));
    return ACL_SUCCESS;
}

aclError main(int argc, char const *argv[]) {
    // 初始化环境
    ACLRT(aclInit(nullptr));

    // 获取传入的参数
    if (argc != 4) {
        // ./main 0 1 0
        std::cout << "Usage: " << argv[0] << " <localDev> <remoteDev> <useLocalHBM>" << std::endl;
        return ACL_ERROR_INVALID_PARAM;
    }
    LOCAL_DEV = atoi(argv[1]);
    REMOTE_DEV = atoi(argv[2]);
    USE_LOCAL_HBM = atoi(argv[3]);

    // 创建管理对象
    aclrtStream stream;
    ACLRT(aclrtSetDevice(LOCAL_DEV));
    ACLRT(aclrtCreateStream(&stream));

    // 如果是跨节点设备，需要单独使能
    int32_t canAccessPeer = 0;
    ACLRT(aclrtDeviceCanAccessPeer(&canAccessPeer, LOCAL_DEV, REMOTE_DEV));
    ACLRT(aclrtSetDevice(REMOTE_DEV));
    ACLRT(aclrtDeviceEnablePeerAccess(LOCAL_DEV, 0));
    ACLRT(aclrtSetDevice(LOCAL_DEV));
    ACLRT(aclrtDeviceEnablePeerAccess(REMOTE_DEV, 0));
    ACLRT(aclrtDeviceCanAccessPeer(&canAccessPeer, LOCAL_DEV, REMOTE_DEV));

    // 测试的主循环
    std::cout << "DataSize(byte),ExecTime(ns),Bandwidth(GB/s)" << std::endl;
    for (uint32_t dataSize = DATA_SIZE_BEGIN; dataSize <= DATA_SIZE_END; dataSize *= 2) {
        float tmpTime = 0;
        for (uint32_t iter = 0; iter < WARMUP_ITER; iter++) {
            ACLRT(run_iter(&tmpTime, BLOCK_DIM, stream, dataSize));
        }
        ACLRT(aclrtSynchronizeStream(stream));

        float totalExecTime = 0;
        for (uint32_t iter = 0; iter < TEST_ITER; iter++) {
            ACLRT(run_iter(&totalExecTime, BLOCK_DIM, stream, dataSize));
        }
        ACLRT(aclrtSynchronizeStream(stream));
        double time_us = (double)totalExecTime / TEST_ITER / REPEAT_COUNT;
        double datasize_gb = (double)dataSize / GB;
        std::cout << dataSize << "," << time_us << "," << datasize_gb / (time_us * 1e-9) * BLOCK_DIM << std::endl;
    }

    // 销毁资源
    ACLRT(aclrtDestroyStream(stream));
    ACLRT(aclrtResetDevice(LOCAL_DEV));
    ACLRT(aclrtResetDevice(REMOTE_DEV));
    ACLRT(aclFinalize());

    return ACL_SUCCESS;
}
