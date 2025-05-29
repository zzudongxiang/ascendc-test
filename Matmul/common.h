#pragma once

#define KB 1024ULL
#define MB 1024ULL * KB
#define GB 1024ULL * MB

#define ACLRT(ACL_RET)                                                                                                  \
    do {                                                                                                                \
        if (ACL_RET != ACL_SUCCESS) {                                                                                   \
            std::cout << __FILE__ << ":" << __LINE__ << ", " << __FUNCTION__ << "(), return " << ACL_RET << std::endl;  \
            return ACL_RET;                                                                                             \
        }                                                                                                               \
    } while (0);

// 是否使用显示的Memcpy调用, 需要确保LOCAL_DEV == REMOTE_DEV
#define MEMCPY_CALL 0
#define MEMCPY_REMOTE_DEV 1

// 16 / 32 / 64 / 128 / 256 / 512 / 1024 / 2048 / 4096 / 8192 / 16384 / 32768 / 65536 / 131072
#define MAT_M 1024UL
#define MAT_N 1024UL
#define MAT_K 1024UL

// 计算所在的设备号和显存所在的设备号
#define LOCAL_DEV 0
#define REMOTE_DEV 1

// 0：KEPP_DTYPE，保持输入的数据类型进行计算；1：ALLOW_FP32_DOWN_PRECISION，允许转换输入数据类型降低精度计算。
#define CUBE_MATH_TYPE (int8_t )1

// 清除L2 Cahce的参数，需要确保DATA_COPY_SIZE*DATA_COPY_REPEAT_COUNT大于192MB
#define BLOCK_DIM 16
#define DATA_COPY_SIZE 32 * KB
#define DATA_COPY_REPEAT_COUNT 8 * KB

// 大矩阵的阈值，大矩阵不适合循环太多次数
#define LOCAL_DEV_BIG_MATMUL_THRESHOLD 8 * KB
#define REMOTE_DEV_BIG_MATMUL_THRESHOLD 4 * KB

// 大矩阵的循环次数
#define WARMUP_ITER_BIG_MATMUL 1
#define TEST_ITER_BIG_MATMUL 3

// 小矩阵的循环次数
#define WARMUP_ITER_SMALL_MATMUL 5
#define TEST_ITER_SMALL_MATMUL 20



