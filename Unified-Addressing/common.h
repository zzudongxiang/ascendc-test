#pragma once

#define KB (1024ULL)
#define MB (1024ULL * KB)
#define GB (1024ULL * MB)

#define ACLRT(ACL_RET)                                                                                               \
    do {                                                                                                             \
        if (ACL_RET != ACL_SUCCESS) {                                                                                \
            std::cout << __FILE__ << ":" << __LINE__ << ", " << __FUNCTION__ << ", return " << ACL_RET << std::endl; \
            return ACL_RET;                                                                                          \
        }                                                                                                            \
    } while (0);

#define BLOCK_DIM           16

#define DATA_SIZE_BEGIN     32
#define DATA_SIZE_END       64ULL * KB
#define WARMUP_ITER         5
#define TEST_ITER           20
#define REPEAT_COUNT        50000ULL
