import os, re
import numpy as np
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
print(f"ROOT_DIR: {ROOT_DIR}")

def read_mnk(file_path):
    with open(file_path, "r") as f:
        content = f.read()
        M = int(re.search(r"#define MAT_M (\d+)", content).group(1))
        N = int(re.search(r"#define MAT_N (\d+)", content).group(1))
        K = int(re.search(r"#define MAT_K (\d+)", content).group(1))
        WARMUP_ITER = int(re.search(r"#define WARMUP_ITER (\d+)", content).group(1))
        TEST_ITER = int(re.search(r"#define TEST_ITER (\d+)", content).group(1))
    print(f"M: {M}, N: {N}, K: {K}, WARMUP_ITER: {WARMUP_ITER}, TEST_ITER: {TEST_ITER}")
    return M, N, K, WARMUP_ITER, TEST_ITER

def gen_golden_data(M, N, K, WARMUP_ITER, TEST_ITER):
    x1_gm = np.random.randint(1, 10, [M, K]).astype(np.float16)
    x2_gm = np.random.randint(1, 10, [K, N]).astype(np.float16)
    golden = (np.matmul(x1_gm.astype(np.float32), x2_gm.astype(np.float32))).astype(np.float32)
    os.system(f"rm -rf {ROOT_DIR}/input && mkdir -p {ROOT_DIR}/input")
    os.system(f"rm -rf {ROOT_DIR}/output && mkdir -p {ROOT_DIR}/output")
    os.system(f"mkdir -p {ROOT_DIR}/input/test && mkdir -p {ROOT_DIR}/output/test")
    os.system(f"mkdir -p {ROOT_DIR}/input/warmup && mkdir -p {ROOT_DIR}/output/warmup")
    for i in range(WARMUP_ITER):
        x1_gm.tofile(f"{ROOT_DIR}/input/warmup/x1_gm_{i}.bin")
        x2_gm.tofile(f"{ROOT_DIR}/input/warmup/x2_gm_{i}.bin")
        golden.tofile(f"{ROOT_DIR}/output/warmup/golden_{i}.bin")
    for i in range(TEST_ITER):
        x1_gm.tofile(f"{ROOT_DIR}/input/test/x1_gm_{i}.bin")
        x2_gm.tofile(f"{ROOT_DIR}/input/test/x2_gm_{i}.bin")
        golden.tofile(f"{ROOT_DIR}/output/test/golden_{i}.bin")


if __name__ == "__main__":
    M, N, K, WARMUP_ITER, TEST_ITER = read_mnk(ROOT_DIR / "common.h")
    gen_golden_data(M, N, K, WARMUP_ITER, TEST_ITER)
