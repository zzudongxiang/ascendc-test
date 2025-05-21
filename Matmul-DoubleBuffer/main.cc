#include "common.h"
#include "acl/acl.h"
#include "data_utils.h"
#include "aclrtlaunch_matmul_kernel.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tiling/platform/platform_ascendc.h"

extern void GenerateTiling(char const *socVersion, uint8_t *tilingBuf);

int32_t run_iter(float *execTime, void *stream, void *workspaceDevice, void *tilingDevice, uint32_t iter, bool isWarmup) {
    size_t aFileSize = MAT_M * MAT_K * sizeof(uint16_t); // uint16_t represent half
    size_t bFileSize = MAT_K * MAT_N * sizeof(uint16_t); // uint16_t represent half
    size_t cFileSize = MAT_M * MAT_N * sizeof(float);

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

    // 读取A矩阵
    uint8_t *aHost;
    uint8_t *aDevice;
    CHECK_ACL(aclrtSetDevice(REMOTE_DEV));
    CHECK_ACL(aclrtMallocHost((void **)(&aHost), aFileSize));
    CHECK_ACL(aclrtMalloc((void **)&aDevice, aFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ReadFile(aFilePath, aFileSize, aHost, aFileSize);
    CHECK_ACL(aclrtMemcpy(aDevice, aFileSize, aHost, aFileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtSetDevice(LOCAL_DEV));

    // 读取B矩阵
    uint8_t *bHost;
    uint8_t *bDevice;
    CHECK_ACL(aclrtSetDevice(REMOTE_DEV));
    CHECK_ACL(aclrtMallocHost((void **)(&bHost), bFileSize));
    CHECK_ACL(aclrtMalloc((void **)&bDevice, bFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ReadFile(bFilePath, bFileSize, bHost, bFileSize);
    CHECK_ACL(aclrtMemcpy(bDevice, bFileSize, bHost, bFileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtSetDevice(LOCAL_DEV));

    // 分配C矩阵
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

    // 启动matmul kernel
    aclrtRecordEvent(startEvent, stream);
    ACLRT_LAUNCH_KERNEL(matmul_kernel)(BLOCK_DIM, stream, aDevice, bDevice, cDevice, workspaceDevice, tilingDevice);
    aclrtRecordEvent(stopEvent, stream);
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // 计算时间
    float elapsedTime;
    aclrtEventElapsedTime(&elapsedTime, startEvent, stopEvent);
    *execTime += elapsedTime * 1e3; // us

    // 将C矩阵写入文件
    CHECK_ACL(aclrtMemcpy(cHost, cFileSize, cDevice, cFileSize, ACL_MEMCPY_DEVICE_TO_HOST));
    WriteFile(cFilePath, cHost, cFileSize);

    // 释放内存
    CHECK_ACL(aclrtFree(aDevice));
    CHECK_ACL(aclrtFree(bDevice));
    CHECK_ACL(aclrtFree(cDevice));
    CHECK_ACL(aclrtFreeHost(aHost));
    CHECK_ACL(aclrtFreeHost(bHost));
    CHECK_ACL(aclrtFreeHost(cHost));
    CHECK_ACL(aclrtDestroyEvent(stopEvent));
    CHECK_ACL(aclrtDestroyEvent(startEvent));
    return 0;
}

int32_t main(int32_t argc, char *argv[]) {
    // 获取tiling数据
    char const *socVersion = SOC_VERSION;
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance(socVersion);
    size_t tilingFileSize = sizeof(TCubeTiling) + sizeof(uint64_t);
    size_t userWorkspaceSize = 0;
    size_t systemWorkspaceSize = static_cast<size_t>(ascendcPlatform->GetLibApiWorkSpaceSize());
    size_t workspaceSize = userWorkspaceSize + systemWorkspaceSize;
    uint8_t *tilingBuf = (uint8_t *)malloc(tilingFileSize);
    GenerateTiling(socVersion, tilingBuf);

    // 初始化acl
    aclrtStream stream;
    CHECK_ACL(aclInit(nullptr));
    CHECK_ACL(aclrtSetDevice(LOCAL_DEV));
    CHECK_ACL(aclrtCreateStream(&stream));

    // 分配workspace
    uint8_t *workspaceDevice;
    CHECK_ACL(aclrtMalloc((void **)&workspaceDevice, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // 读取tiling数据
    uint8_t *tilingHost;
    uint8_t *tilingDevice;
    CHECK_ACL(aclrtMallocHost((void **)(&tilingHost), tilingFileSize));
    CHECK_ACL(aclrtMalloc((void **)&tilingDevice, tilingFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtMemcpy(tilingHost, tilingFileSize, tilingBuf, tilingFileSize, ACL_MEMCPY_HOST_TO_HOST));
    CHECK_ACL(aclrtMemcpy(tilingDevice, tilingFileSize, tilingHost, tilingFileSize, ACL_MEMCPY_HOST_TO_DEVICE));

    float tmpTime = 0.0f;
    for (uint32_t iter = 0; iter < WARMUP_ITER; iter++) {
        CHECK_ACL(run_iter(&tmpTime, stream, workspaceDevice, tilingDevice, iter, true));
    }
    CHECK_ACL(aclrtSynchronizeStream(stream));

    float totalTime = 0.0f;
    for (uint32_t iter = 0; iter < TEST_ITER; iter++) {
        CHECK_ACL(run_iter(&totalTime, stream, workspaceDevice, tilingDevice, iter, false));
    }
    printf("Matmul time: %f us\n", totalTime / TEST_ITER);

    // 释放内存
    CHECK_ACL(aclrtFree(tilingDevice));
    CHECK_ACL(aclrtFreeHost(tilingHost));
    CHECK_ACL(aclrtFree(workspaceDevice));
    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(LOCAL_DEV));
    CHECK_ACL(aclrtResetDevice(REMOTE_DEV));
    CHECK_ACL(aclFinalize());
    free(tilingBuf);
    return 0;
}
