#include "acl/acl.h"
#include "aclrtlaunch_matmul_kernel.h"
#include "common.h"
#include "data_utils.h"

int32_t run_iter(float *execTime, void *stream, uint32_t iter, bool isWarmup) {
    // 获取文件路径
    char aFilePath[PATH_MAX_LEN];
    char bFilePath[PATH_MAX_LEN];
    char cFilePath[PATH_MAX_LEN];
    if (isWarmup) {
        snprintf(aFilePath, sizeof(aFilePath), "./input/warmup/x1_gm_%d.bin", iter);
        snprintf(bFilePath, sizeof(bFilePath), "./input/warmup/x2_gm_%d.bin", iter);
        snprintf(cFilePath, sizeof(cFilePath), "./output/warmup/output_%d.bin", iter);
    } else {
        snprintf(aFilePath, sizeof(aFilePath), "./input/test/x1_gm_%d.bin", iter);
        snprintf(bFilePath, sizeof(bFilePath), "./input/test/x2_gm_%d.bin", iter);
        snprintf(cFilePath, sizeof(cFilePath), "./output/test/output_%d.bin", iter);
    }
    printf("aFilePath: %s\n", aFilePath);
    printf("bFilePath: %s\n", bFilePath);
    printf("cFilePath: %s\n", cFilePath);

    // 获取文件大小
    size_t aFileSize = MAT_M * MAT_K * sizeof(int16_t);  // uint16_t represent half
    size_t bFileSize = MAT_K * MAT_N * sizeof(int16_t);  // uint16_t represent half
    size_t cFileSize = MAT_M * MAT_N * sizeof(float);

    // 读取A矩阵的值
    uint8_t *aHost;
    uint8_t *aDevice;
    CHECK_ACL(aclrtSetDevice(REMOTE_DEV));
    CHECK_ACL(aclrtMallocHost((void **)(&aHost), aFileSize));
    CHECK_ACL(aclrtMalloc((void **)&aDevice, aFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ReadFile(aFilePath, aFileSize, aHost, aFileSize);
    CHECK_ACL(aclrtMemcpy(aDevice, aFileSize, aHost, aFileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtSetDevice(LOCAL_DEV));

    // 读取B矩阵的值
    uint8_t *bHost;
    uint8_t *bDevice;
    CHECK_ACL(aclrtSetDevice(REMOTE_DEV));
    CHECK_ACL(aclrtMallocHost((void **)(&bHost), bFileSize));
    CHECK_ACL(aclrtMalloc((void **)&bDevice, bFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ReadFile("./input/x2_gm_0.bin", bFileSize, bHost, bFileSize);
    CHECK_ACL(aclrtMemcpy(bDevice, bFileSize, bHost, bFileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtSetDevice(LOCAL_DEV));

    // 准备接收C矩阵的内存空间
    uint8_t *cHost;
    uint8_t *cDevice;
    CHECK_ACL(aclrtSetDevice(REMOTE_DEV));
    CHECK_ACL(aclrtMallocHost((void **)(&cHost), cFileSize));
    CHECK_ACL(aclrtMalloc((void **)&cDevice, cFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtSetDevice(LOCAL_DEV));

    // 创建事件
    aclrtEvent startEvent, stopEvent;
    aclrtCreateEvent(&startEvent);
    aclrtCreateEvent(&stopEvent);

    // 执行Kernel
    aclrtRecordEvent(startEvent, stream);
    ACLRT_LAUNCH_KERNEL(matmul_kernel)(BLOCK_DIM, stream, aDevice, bDevice, cDevice);
    aclrtRecordEvent(stopEvent, stream);
    CHECK_ACL(aclrtSynchronizeStream(stream));
    float elapsedTime;
    aclrtEventElapsedTime(&elapsedTime, startEvent, stopEvent);
    *execTime += elapsedTime * 1e3; // us

    // 将C矩阵的值从设备内存复制到主机内存
    CHECK_ACL(aclrtMemcpy(cHost, cFileSize, cDevice, cFileSize, ACL_MEMCPY_DEVICE_TO_HOST));
    WriteFile(cFilePath, cHost, cFileSize);

    // 释放内存
    CHECK_ACL(aclrtFree(aDevice));
    CHECK_ACL(aclrtFreeHost(aHost));
    CHECK_ACL(aclrtFree(bDevice));
    CHECK_ACL(aclrtFreeHost(bHost));
    CHECK_ACL(aclrtFree(cDevice));
    CHECK_ACL(aclrtFreeHost(cHost));
    CHECK_ACL(aclrtDestroyEvent(startEvent));
    CHECK_ACL(aclrtDestroyEvent(stopEvent));
    return 0;
}

int32_t main(int32_t argc, char *argv[]) {
    aclrtStream stream;
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(LOCAL_DEV));
    CHECK_ACL(aclrtCreateStream(&stream));

    float tmpTime = 0.0f;
    for (uint32_t iter = 0; iter < WARMUP_ITER; iter++) {
        CHECK_ACL(run_iter(&tmpTime, stream, iter, true));
    }
    CHECK_ACL(aclrtSynchronizeStream(stream));

    float totalTime = 0.0f;
    for (uint32_t iter = 0; iter < TEST_ITER; iter++) {
        CHECK_ACL(run_iter(&totalTime, stream, iter, false));
    }
    printf("Matmul time: %f us\n", totalTime / TEST_ITER);

    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(LOCAL_DEV));
    CHECK_ACL(aclrtResetDevice(REMOTE_DEV));
    CHECK_ACL(aclFinalize());

    return 0;
}
