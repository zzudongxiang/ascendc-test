#include <algorithm>
#include <chrono>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>
#include "hccl/hccl.h"
#include "hccl/hccl_types.h"

#define KB (1024L)
#define MB (1024L * KB)
#define GB (1024L * MB)

#define ACLCHECK(ret)                                                                          \
    do {                                                                                       \
        if (ret != ACL_SUCCESS) {                                                              \
            printf("acl interface return err %s:%d, retcode: %d \n", __FILE__, __LINE__, ret); \
            return ret;                                                                        \
        }                                                                                      \
    } while (0)

int32_t localDeviceId = 0;
int32_t remoteDeviceId = 1;

uint32_t beginDataSize = 4;
uint32_t endDataSize = 1 * GB;
uint32_t warmupIter = 5;
uint32_t testIter = 20;

int run_iter(float *execTime, void *stream, uint32_t dataSize) {
    void *localHBM;
    void *remoteHBM;
    float duration = 0;
    aclrtEvent startEvent, stopEvent;

    // 创建stream计时事件
    ACLCHECK(aclrtSetDevice(localDeviceId));
    ACLCHECK(aclrtCreateEvent(&stopEvent));
    ACLCHECK(aclrtCreateEvent(&startEvent));

    // 分配内存空间
    ACLCHECK(aclrtSetDevice(localDeviceId));
    ACLCHECK(aclrtMalloc(&localHBM, dataSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ACLCHECK(aclrtSetDevice(remoteDeviceId));
    ACLCHECK(aclrtMalloc(&remoteHBM, dataSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // 检查内存是否分配成功
    if (localHBM == nullptr || remoteHBM == nullptr) {
        std::cout << "malloc failed, dataSize: " << dataSize << ", localDeviceId: " << localDeviceId
                  << ", remoteDeviceId: " << remoteDeviceId << std::endl;
        return -1;
    }

    // 启动peer access
    ACLCHECK(aclrtSetDevice(localDeviceId));
    ACLCHECK(aclrtDeviceEnablePeerAccess(remoteDeviceId, 0));
    ACLCHECK(aclrtSetDevice(remoteDeviceId));
    ACLCHECK(aclrtDeviceEnablePeerAccess(localDeviceId, 0));

    // 开始复制数据
    ACLCHECK(aclrtSetDevice(localDeviceId));
    ACLCHECK(aclrtRecordEvent(startEvent, stream));
    ACLCHECK(aclrtMemcpy(localHBM, dataSize, remoteHBM, dataSize, ACL_MEMCPY_DEVICE_TO_DEVICE));
    ACLCHECK(aclrtRecordEvent(stopEvent, stream));
    ACLCHECK(aclrtSynchronizeStream(stream));

    // 计算时间
    ACLCHECK(aclrtEventElapsedTime(&duration, startEvent, stopEvent));
    *execTime += duration * 1e3; // us

    // 销毁资源
    ACLCHECK(aclrtFree(localHBM));
    ACLCHECK(aclrtFree(remoteHBM));
    return 0;
}

int main() {
    // 初始化HCCL
    aclrtStream stream;
    ACLCHECK(aclInit(nullptr));

    ACLCHECK(aclrtSetDevice(localDeviceId));
    ACLCHECK(aclrtCreateStream(&stream));

    std::cout << "DataSize(byte),ExecTime(us),Bandwidth(GB/s)" << std::endl;
    for (uint32_t dataSize = beginDataSize; dataSize <= endDataSize; dataSize *= 2) {
        float tmpTime = 0;
        for (uint32_t i = 0; i < warmupIter; i++) {
            run_iter(&tmpTime, stream, dataSize);
        }
        ACLCHECK(aclrtSynchronizeStream(stream));

        float totalExecTime = 0;
        for (uint32_t i = 0; i < testIter; i++) {
            run_iter(&totalExecTime, stream, dataSize);
        }
        ACLCHECK(aclrtSynchronizeStream(stream));
        double time_s = ((double)totalExecTime / testIter) * 1e-6;
        double bandwidth = ((double)dataSize / GB) / time_s;
        std::cout << dataSize << "," << time_s << "," << bandwidth << std::endl;
    }

    ACLCHECK(aclrtDestroyStream(stream));
    ACLCHECK(aclrtResetDevice(localDeviceId));
    ACLCHECK(aclrtResetDevice(remoteDeviceId));
    ACLCHECK(aclFinalize());
    return 0;
}