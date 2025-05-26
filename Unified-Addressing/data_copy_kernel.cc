#include "common.h"
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void load_ub_uint8_kernel(GM_ADDR hbmAddr, uint32_t dataSize) {
    AscendC::TPipe pipe;
    AscendC::GlobalTensor<uint8_t> gmTensor;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> dataCopyQueue;

    uint32_t offsetAddr = (dataSize / AscendC::GetBlockNum()) * AscendC::GetBlockIdx();
    gmTensor.SetGlobalBuffer((__gm__ uint8_t*)hbmAddr + offsetAddr);
    pipe.InitBuffer(dataCopyQueue, 1, dataSize);

    AscendC::LocalTensor<uint8_t> localCache = dataCopyQueue.AllocTensor<uint8_t>();
    for (uint32_t i = 0; i < REPEAT_COUNT; i++) {
        AscendC::DataCopy(localCache, gmTensor[i * dataSize], dataSize);
    }
}

void data_copy_kernel_do(uint32_t blockDim, void* stream, void* hbmAddr, uint32_t dataSize) {
    // 不同的测试条件，使用不同的核函数
    load_ub_uint8_kernel<<<blockDim, nullptr, stream>>>((uint8_t*)hbmAddr, dataSize);
}
