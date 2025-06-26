#include <chrono>
#include <memory>
#include <thread>
#include <vector>
#include <iostream>
#include <algorithm>
#include <mpi.h>
#include <unistd.h>
#include "hccl/hccl.h"
#include "hccl/hccl_types.h"

#define KB (1024L)
#define MB (1024L * KB)
#define GB (1024L * MB)

#define ACLCHECK(ret) \
    do { \
        if (ret != ACL_SUCCESS) { \
            printf("acl interface return err %s:%d, retcode: %d \n", __FILE__, __LINE__, ret); \
            return ret; \
        } \
    } while (0)

// 用于MPI传递的内存指针结构体
struct MemPointerInfo {
    uint64_t addr;  // 内存地址
    uint64_t size;  // 内存大小
};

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

    uint32_t local_dev = atoi(argv[1]);
    uint32_t remote_dev = atoi(argv[2]);
    uint64_t data_size = (uint64_t)10 * GB / sizeof(float);  // 默认测试1GB数据
    uint64_t n_loop = 100;  // 默认循环100次

    float *srcBuff = nullptr;
    float *dstBuff = nullptr;
    aclrtStream stream;
    MemPointerInfo remoteMemInfo = {0, 0};

    // 初始化ACL
    ACLCHECK(aclInit(nullptr));

    if (rank == 1) {
        // remote进程负责申请目标内存
        ACLCHECK(aclrtSetDevice(remote_dev));
        ACLCHECK(aclrtCreateStream(&stream));
        ACLCHECK(aclrtMalloc((void **)&dstBuff, data_size * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));
        
        // 将目标内存指针信息打包
        remoteMemInfo.addr = reinterpret_cast<uint64_t>(dstBuff);
        remoteMemInfo.size = data_size * sizeof(float);
        
        // 发送内存指针信息给主进程
        MPI_Send(&remoteMemInfo, sizeof(MemPointerInfo), MPI_BYTE, 0, 0, MPI_COMM_WORLD);

        // 启用Peer Access
        // ACLCHECK(aclrtDeviceEnablePeerAccess(local_dev, 0));
    } else if (rank == 0) {
        // 主进程设置设备并分配源内存
        ACLCHECK(aclrtSetDevice(local_dev));
        ACLCHECK(aclrtCreateStream(&stream));

        ACLCHECK(aclrtMalloc((void **)&srcBuff, data_size * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST));

        // 接收remote内存指针信息
        MPI_Recv(&remoteMemInfo, sizeof(MemPointerInfo), MPI_BYTE, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        dstBuff = reinterpret_cast<float*>(remoteMemInfo.addr);

        // 启用Peer Access
        // ACLCHECK(aclrtDeviceEnablePeerAccess(remote_dev, 0));

        // 开始性能测试
        auto start_time = std::chrono::high_resolution_clock::now();

        for (uint64_t i = 0; i < n_loop; i++) {
            ACLCHECK(aclrtMemcpyAsync(dstBuff, remoteMemInfo.size, srcBuff, remoteMemInfo.size, 
                                    ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
        }

        ACLCHECK(aclrtSynchronizeStream(stream));

        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count();
        double total_seconds = duration_ms / 1000.0;

        double data_size_GB = static_cast<double>(remoteMemInfo.size) / GB;
        double total_data_transferred_GB = data_size_GB * n_loop;
        double bandwidth_GBps = total_data_transferred_GB / total_seconds;

        std::cout << "data_size: " << data_size_GB << " GB" << std::endl;
        std::cout << "Total copy time: " << duration_ms << " ms" << std::endl;
        std::cout << "Performance: " << bandwidth_GBps << " GB/s" << std::endl;
    }

    // 同步所有进程
    MPI_Barrier(MPI_COMM_WORLD);

    // 清理资源
    ACLCHECK(aclrtDestroyStream(stream));
    if (rank == 0) {
        ACLCHECK(aclrtFree(srcBuff));
    } else {
        ACLCHECK(aclrtFree(dstBuff));
    }
    ACLCHECK(aclrtResetDevice(rank == 0 ? local_dev : remote_dev));
    
    if (rank == 0) {
        ACLCHECK(aclFinalize());
    }

    MPI_Finalize();
    return 0;
} 