import os
import sys
import numpy as np

# for float32
relative_tol = 1e-6
absolute_tol = 1e-9
error_tol = 1e-4


def verify_result(output, golden):
    file_name = os.path.basename(output)
    output = np.fromfile(output, dtype=np.float32).reshape(-1)
    golden = np.fromfile(golden, dtype=np.float32).reshape(-1)
    different_element_results = np.isclose(
        output,
        golden,
        rtol=relative_tol,
        atol=absolute_tol,
        equal_nan=True)
    different_element_indexes = np.where(different_element_results == False)[0]
    error_ratio = float(different_element_indexes.size) / golden.size
    if error_ratio <= error_tol:
        print(f"\033[92m{file_name} >> ErrorRatio: {error_ratio:.4f}, Tolerance: {error_tol:.4f}, Test Pass\033[0m")
    else:
        print(f"\033[91m{file_name} >> ErrorRatio: {error_ratio:.4f}, Tolerance: {error_tol:.4f}, Test Failed\033[0m")
    return error_ratio <= error_tol


if __name__ == '__main__':
    try:
        res = verify_result(sys.argv[1], sys.argv[2])
        if not res:
            raise ValueError("[ERROR] Result Error")
    except Exception as e:
        print(e)
        sys.exit(1)
