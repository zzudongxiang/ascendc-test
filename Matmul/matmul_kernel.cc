#include "matmul_kernel.h"

extern "C" __global__ __aicore__ void matmul_kernel(GM_ADDR a, GM_ADDR b, GM_ADDR c)
{
    MatmulKernel op;
    op.Init(a, b, c);
    op.Process();
}
