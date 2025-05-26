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

// 16 / 32 / 64 / 128 / 256 / 512 / 1024 / 2048 / 4096 / 8192 / 16384 / 32768 / 65536 / 131072
#define MAT_M 1024UL
#define MAT_N 1024UL
#define MAT_K 1024UL

// 0：KEPP_DTYPE，保持输入的数据类型进行计算；1：ALLOW_FP32_DOWN_PRECISION，允许转换输入数据类型降低精度计算。
#define CUBE_MATH_TYPE (int8_t )1

#define LOCAL_DEV 0
#define REMOTE_DEV 1

#define LOCAL_DEV_BIG_MATMUL_THRESHOLD 8 * KB
#define REMOTE_DEV_BIG_MATMUL_THRESHOLD 16 * KB

#define WARMUP_ITER_BIG_MATMUL 3
#define TEST_ITER_BIG_MATMUL 5

#define WARMUP_ITER_SMALL_MATMUL 20
#define TEST_ITER_SMALL_MATMUL 5000



