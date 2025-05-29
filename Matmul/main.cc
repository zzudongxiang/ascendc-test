#include <cmath>
#include <vector>
#include <iostream>
#include "common.h"
#include "acl/acl.h"
#include "aclnnop/aclnn_matmul.h"

extern void data_copy_kernel_do(uint32_t blockDim, void* stream, void* hbmAddr, uint32_t dataSize);

int64_t GetShapeSize(std::vector<int64_t> const& shape) {
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

template <typename T>
int CreateAclTensor(std::vector<T> const& hostData, std::vector<int64_t> const& shape, void** deviceAddr,
                    aclDataType dataType, aclTensor** tensor) {
    ACLRT(aclrtSetDevice(REMOTE_DEV));
    auto size = GetShapeSize(shape) * sizeof(T);
    ACLRT(aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST));
    ACLRT(aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE));

    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    ACLRT(aclrtSetDevice(LOCAL_DEV));
    return 0;
}

int clear_l2_cache(void* stream, void* hbmAddr, uint32_t dataSize) {
    data_copy_kernel_do(BLOCK_DIM, stream, hbmAddr, dataSize);
    return 0;
}

int main() {
    // 初始化环境
    aclrtStream stream;
    ACLRT(aclInit(nullptr));
    ACLRT(aclrtSetDevice(LOCAL_DEV));
    ACLRT(aclrtCreateStream(&stream));

    // 创建tensor
    aclTensor* out;
    aclTensor* self;
    aclTensor* mat2;
    void* l2_cache_addr;
    void* outDeviceAddr;
    void* selfDeviceAddr;
    void* mat2DeviceAddr;
    std::vector<int64_t> selfShape = {MAT_M, MAT_K};
    std::vector<int64_t> mat2Shape = {MAT_K, MAT_N};
    std::vector<int64_t> outShape = {MAT_M, MAT_N};
    std::vector<float> outHostData(GetShapeSize(outShape), 0);
    std::vector<float> selfHostData(GetShapeSize(selfShape), 1);
    std::vector<float> mat2HostData(GetShapeSize(mat2Shape), 1);
    ACLRT(CreateAclTensor(outHostData, outShape, &outDeviceAddr, aclDataType::ACL_FLOAT, &out));
    ACLRT(CreateAclTensor(selfHostData, selfShape, &selfDeviceAddr, aclDataType::ACL_FLOAT, &self));
    ACLRT(CreateAclTensor(mat2HostData, mat2Shape, &mat2DeviceAddr, aclDataType::ACL_FLOAT, &mat2));

    // 模拟跨节点拷贝
    void *tmp_1_local;
    void *tmp_2_local;
    void *tmp_3_local;
    void *tmp_1_remote;
    void *tmp_2_remote;
    void *tmp_3_remote;
    auto size_self = GetShapeSize(selfShape) * sizeof(aclDataType::ACL_FLOAT);
    auto size_mat = GetShapeSize(mat2Shape) * sizeof(aclDataType::ACL_FLOAT);
    auto size_out = GetShapeSize(outShape) * sizeof(aclDataType::ACL_FLOAT);
    ACLRT(aclrtSetDevice(MEMCPY_REMOTE_DEV));
    ACLRT(aclrtMalloc(&tmp_1_remote, size_self, ACL_MEM_MALLOC_HUGE_FIRST));
    ACLRT(aclrtMalloc(&tmp_2_remote, size_mat, ACL_MEM_MALLOC_HUGE_FIRST));
    ACLRT(aclrtMalloc(&tmp_3_remote, size_out, ACL_MEM_MALLOC_HUGE_FIRST));
    ACLRT(aclrtSetDevice(LOCAL_DEV));
    ACLRT(aclrtMalloc(&tmp_1_local, size_self, ACL_MEM_MALLOC_HUGE_FIRST));
    ACLRT(aclrtMalloc(&tmp_2_local, size_mat, ACL_MEM_MALLOC_HUGE_FIRST));
    ACLRT(aclrtMalloc(&tmp_3_local, size_out, ACL_MEM_MALLOC_HUGE_FIRST));

    // 产生垃圾数据，避免cache命中
    ACLRT(aclrtMalloc(&l2_cache_addr, DATA_COPY_SIZE * DATA_COPY_REPEAT_COUNT, ACL_MEM_MALLOC_HUGE_FIRST));

    // 获取workspace大小
    void* workspaceAddr;
    uint64_t workspaceSize;
    aclOpExecutor* executor;
    ACLRT(aclnnMatmulGetWorkspaceSize(self, mat2, out, CUBE_MATH_TYPE, &workspaceSize, &executor));

    // 判断是否为大矩阵，确定循环次数
    bool is_local_dev = LOCAL_DEV == REMOTE_DEV;
    bool is_big_matmul = MAT_M >= (is_local_dev ? LOCAL_DEV_BIG_MATMUL_THRESHOLD : REMOTE_DEV_BIG_MATMUL_THRESHOLD)
                         || MAT_K >= (is_local_dev ? LOCAL_DEV_BIG_MATMUL_THRESHOLD : REMOTE_DEV_BIG_MATMUL_THRESHOLD)
                         || MAT_N >= (is_local_dev ? LOCAL_DEV_BIG_MATMUL_THRESHOLD : REMOTE_DEV_BIG_MATMUL_THRESHOLD);
    int warmup_iter = is_big_matmul ? WARMUP_ITER_BIG_MATMUL : WARMUP_ITER_SMALL_MATMUL;
    int test_iter = is_big_matmul ? TEST_ITER_BIG_MATMUL : TEST_ITER_SMALL_MATMUL;

    // 创建事件
    std::vector<aclrtEvent> stopEvents(test_iter);
    std::vector<aclrtEvent> startEvents(test_iter);
    for (int i = 0; i < test_iter; i++) {
        ACLRT(aclrtCreateEvent(&stopEvents[i]));
        ACLRT(aclrtCreateEvent(&startEvents[i]));
    }

    // 打印参数
    std::cout << "MAT_M: " << MAT_M << ", MAT_N: " << MAT_N << ", MAT_K: " << MAT_K
              << ", local device: " << LOCAL_DEV << ", remote device: " << REMOTE_DEV
              << ", is_big_matmul: " << is_big_matmul << ", warmup_iter: " << warmup_iter
              << ", test_iter: " << test_iter << std::endl;
    if (workspaceSize > 0) {
        std::cout << "workspaceSize: " << workspaceSize << std::endl;
        ACLRT(aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST));
    }

    // 预热
    for (int i = 0; i < warmup_iter; i++) {
        ACLRT(aclnnMatmulGetWorkspaceSize(self, mat2, out, CUBE_MATH_TYPE, &workspaceSize, &executor));
        ACLRT(aclnnMatmul(workspaceAddr, workspaceSize, executor, stream));
    }

    // 测试
    for (int i = 0; i < test_iter; i++) {
        ACLRT(aclnnMatmulGetWorkspaceSize(self, mat2, out, CUBE_MATH_TYPE, &workspaceSize, &executor));
        clear_l2_cache(stream, l2_cache_addr, DATA_COPY_SIZE);
        ACLRT(aclrtRecordEvent(startEvents[i], stream));
        ACLRT(aclnnMatmul(workspaceAddr, workspaceSize, executor, stream));
#if MEMCPY_CALL && LOCAL_DEV == REMOTE_DEV
        ACLRT(aclrtMemcpyAsync(tmp_1_local, size_self, tmp_1_remote, size_self, ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
        ACLRT(aclrtMemcpyAsync(tmp_2_local, size_mat, tmp_2_remote, size_mat, ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
        ACLRT(aclrtMemcpyAsync(tmp_3_remote, size_out, tmp_3_local, size_out, ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
#endif
        ACLRT(aclrtRecordEvent(stopEvents[i], stream));
    }

    // 计算时间
    float totalTime = 0;
    ACLRT(aclrtSynchronizeStream(stream));
    for (int i = 0; i < test_iter; i++) {
        float time = 0;
        aclrtEventElapsedTime(&time, startEvents[i], stopEvents[i]);
        totalTime += time;
    }
    float flops = MAT_M * MAT_K * MAT_N * 2 * 1e-12;  // TFLOPS
    float time_s = totalTime * 1e-3 / test_iter;      // s

    // 打印结果
    // auto size = GetShapeSize(outShape);
    // std::vector<float> resultData(size, 0);
    // ACLRT(aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), outDeviceAddr,
    //                   size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST));
    // for (int64_t i = 0; i < std::min(size, 100L); i++) {
    //     std::cout << "result[" << i << "] is: " << resultData[i] << std::endl;
    // }
    std::cout << "Matmul time: " << time_s * 1e6 << " us (" << flops / time_s << " TFLOPS)" << std::endl;

    // 释放资源
    aclDestroyTensor(out);
    aclDestroyTensor(self);
    aclDestroyTensor(mat2);
    aclrtFree(l2_cache_addr);
    aclrtFree(workspaceAddr);
    aclrtFree(outDeviceAddr);
    aclrtFree(selfDeviceAddr);
    aclrtFree(mat2DeviceAddr);
    aclrtDestroyStream(stream);
    aclrtResetDevice(LOCAL_DEV);
    aclrtResetDevice(REMOTE_DEV);
    aclFinalize();
    return 0;
}
