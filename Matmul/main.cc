#include "acl/acl.h"
#include "data_utils.h"
#include "aclrtlaunch_matmul_kernel.h"

int32_t main(int32_t argc, char *argv[])
{
    uint32_t M = 32;
    uint32_t N = 32;
    uint32_t K = 32;
    size_t aFileSize = M * K * sizeof(int16_t); // uint16_t represent half
    size_t bFileSize = K * N * sizeof(int16_t); // uint16_t represent half
    size_t cFileSize = M * N * sizeof(float);
    uint32_t blockDim = 1;

    CHECK_ACL(aclInit(nullptr));
    int32_t deviceId = 0;
    int32_t deviceId_remote = 1;
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    uint8_t *aHost;
    uint8_t *aDevice;
    CHECK_ACL(aclrtSetDevice(deviceId_remote));
    CHECK_ACL(aclrtMallocHost((void **)(&aHost), aFileSize));
    CHECK_ACL(aclrtMalloc((void **)&aDevice, aFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ReadFile("./input/x1_gm.bin", aFileSize, aHost, aFileSize);
    CHECK_ACL(aclrtMemcpy(aDevice, aFileSize, aHost, aFileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtSetDevice(deviceId));

    uint8_t *bHost;
    uint8_t *bDevice;
    CHECK_ACL(aclrtSetDevice(deviceId_remote));
    CHECK_ACL(aclrtMallocHost((void **)(&bHost), bFileSize));
    CHECK_ACL(aclrtMalloc((void **)&bDevice, bFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    ReadFile("./input/x2_gm.bin", bFileSize, bHost, bFileSize);
    CHECK_ACL(aclrtMemcpy(bDevice, bFileSize, bHost, bFileSize, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtSetDevice(deviceId));

    uint8_t *cHost;
    uint8_t *cDevice;
    CHECK_ACL(aclrtSetDevice(deviceId_remote));
    CHECK_ACL(aclrtMallocHost((void **)(&cHost), cFileSize));
    CHECK_ACL(aclrtMalloc((void **)&cDevice, cFileSize, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK_ACL(aclrtSetDevice(deviceId));

    aclrtEvent startEvent, stopEvent;
    aclrtCreateEvent(&startEvent);
    aclrtCreateEvent(&stopEvent);

    aclrtRecordEvent(startEvent, stream);
    ACLRT_LAUNCH_KERNEL(matmul_kernel)(blockDim, stream, aDevice, bDevice, cDevice);
    aclrtRecordEvent(stopEvent, stream);
    CHECK_ACL(aclrtSynchronizeStream(stream));
    float elapsedTime;
    aclrtEventElapsedTime(&elapsedTime, startEvent, stopEvent);
    printf("matmul_kernel time: %f ms\n", elapsedTime);

    CHECK_ACL(aclrtMemcpy(cHost, cFileSize, cDevice, cFileSize, ACL_MEMCPY_DEVICE_TO_HOST));
    WriteFile("./output/output.bin", cHost, cFileSize);

    CHECK_ACL(aclrtFree(aDevice));
    CHECK_ACL(aclrtFreeHost(aHost));
    CHECK_ACL(aclrtFree(bDevice));
    CHECK_ACL(aclrtFreeHost(bHost));
    CHECK_ACL(aclrtFree(cDevice));
    CHECK_ACL(aclrtFreeHost(cHost));

    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    return 0;
}
