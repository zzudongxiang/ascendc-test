#include <chrono>  // 新增头文件，用于高精度计时
#include <memory>
#include <thread>
#include <vector>
#include <iostream>
#include <algorithm>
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

int main(int argc, char *argv[])
{
    uint64_t data_size = (uint64_t)30 * GB / sizeof(float);
    int32_t src_device_id = 0;  // 源设备设为NPU 0
    int32_t dst_device_id = 2;  // 目标设备设为NPU 1
    uint64_t n_loop = 100;

    float *srcBuff;
    float *dstBuff;
    aclrtStream stream;

    // 先设置当前运行设备为源设备（NPU 0），并创建流
    ACLCHECK(aclrtSetDevice(src_device_id));
    ACLCHECK(aclrtCreateStream(&stream));

    // 在源设备(NPU 0)上分配内存
    ACLCHECK(aclrtMalloc((void **)&srcBuff, data_size * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));

    // 切换到目标设备(NPU 1)，分配目标内存
    ACLCHECK(aclrtSetDevice(dst_device_id));
    ACLCHECK(aclrtMalloc((void **)&dstBuff, data_size * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));

    // 回到源设备进行拷贝操作
    ACLCHECK(aclrtSetDevice(src_device_id));

    // 启动peer access
    ACLCHECK(aclrtSetDevice(dst_device_id));
    ACLCHECK(aclrtDeviceEnablePeerAccess(src_device_id, 0));
    ACLCHECK(aclrtSetDevice(src_device_id));
    ACLCHECK(aclrtDeviceEnablePeerAccess(dst_device_id, 0));

    auto start_time = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < n_loop; i++)
    {
        // 异步Copy的带宽是同步Copy的两倍
        // ACLCHECK(aclrtMemcpyAsync(dstBuff, data_size * sizeof(float), srcBuff, data_size * sizeof(float), ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
        ACLCHECK(aclrtMemcpy(dstBuff, data_size * sizeof(float), srcBuff, data_size * sizeof(float), ACL_MEMCPY_DEVICE_TO_DEVICE));
    }

    ACLCHECK(aclrtSynchronizeStream(stream));

    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count();
    double total_seconds = duration_ms / 1000.0;

    double data_size_GB = static_cast<double>(data_size * sizeof(float)) / (1024 * 1024 * 1024);
    double total_data_transferred_GB = data_size_GB * n_loop;
    double bandwidth_GBps = total_data_transferred_GB / total_seconds;

    printf("Total copy time: %lld ms\n", duration_ms);
    printf("Performance: %.2f GB/s\n", bandwidth_GBps);

    // 清理资源
    ACLCHECK(aclrtFree(srcBuff));
    ACLCHECK(aclrtFree(dstBuff));
    ACLCHECK(aclrtDestroyStream(stream));
    ACLCHECK(aclFinalize());

    return 0;
}
