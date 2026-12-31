
from .core import Matrix, identity
from . import operations
import math 


def _validate_tol(tol = 1e-9):
    if not operations._is_scalar(tol):
        raise TypeError("输入值必须为合法标量")
    if tol < 0 or not math.isfinite(tol):
        raise ValueError("误差容限不能为负数或者是无穷")

def _is_close(x, y, tol = 1e-9):
    return abs(x - y) <= tol

# 零矩阵
def is_zero(a, tol = 1e-9):
    if not isinstance(a, Matrix):
        raise TypeError("输入必须为矩阵")
    _validate_tol(tol)
    data = a.to_list()
    for r in range(a.rows):
        for c in range(a.cols):
            if not _is_close(data[r][c], 0, tol):
                return False
    return True

#校验参数 + 返回是否为方阵
def _check_square_and_tol(a,tol):
    if not isinstance(a, Matrix):
        raise TypeError("输入必须为矩阵")
    _validate_tol(tol)
    return a.is_square

# 单位矩阵
def is_identity(a, tol = 1e-9):
    if not _check_square_and_tol(a, tol):
        return False
    data = a.to_list()
    for r in range(a.rows):
        for c in range(a.cols):
            if r == c:
                if not _is_close(data[r][c], 1, tol):
                    return False
            else:
                if not _is_close(data[r][c], 0, tol):
                    return False
    return True

# 对角矩阵
def is_diagonal(a, tol=1e-9):
    if not _check_square_and_tol(a, tol):
        return False
    data = a.to_list()
    for r in range(a.rows):
        for c in range(a.cols):
            if r != c and not _is_close(data[r][c], 0, tol):
                return False
    return True

# 上三角矩阵
def is_upper_triangular(a, tol=1e-9):
    if not _check_square_and_tol(a, tol):
        return False
    data = a.to_list()
    for r in range(a.rows):
        for c in range(a.cols):
            if r > c and not _is_close(data[r][c], 0, tol):
                return False
    return True

# 下三角矩阵
def is_lower_triangular(a, tol=1e-9):
    if not _check_square_and_tol(a, tol):
        return False
    data = a.to_list()
    for r in range(a.rows):
        for c in range(a.cols):
            if r < c and not _is_close(data[r][c], 0, tol):
                return False
    return True

# 方阵近相似
def _square_close(a, b, tol = 1e-9):
    if not _check_square_and_tol(a, tol) or not _check_square_and_tol(b, tol):
        return False
    if a.shape != b.shape:
        return False
    a_data = a.to_list()
    b_data = b.to_list()

    for r in range(a.rows):
        for c in range(a.cols):
            if not _is_close(a_data[r][c], b_data[r][c], tol):
                return False
    return True

# 对称矩阵
def is_symmetric(a, tol = 1e-9):
    if not _check_square_and_tol(a, tol):
        return False
    return _square_close(a, a.T, tol)

# 反对称矩阵
def is_skew_symmetric(a, tol = 1e-9):
    if not _check_square_and_tol(a, tol):
        return False
    return _square_close(a, -a.T, tol)

# 正交矩阵
def is_orthogonal(a, tol = 1e-9):
    if not _check_square_and_tol(a, tol):
        return False
    return _square_close(a @ a.T, identity(a.rows), tol)

# 可逆矩阵
def is_invertible(a, tol = 1e-9):
    if not _check_square_and_tol(a, tol):
        return False
    data = a.to_list()
    n = a.rows
    # 使用高斯消元法判断是否可逆
    for col in range(n):
        pivot_row = col
        max_value = abs(data[col][col])
        for r in range(col, n):
            if abs(data[r][col]) > max_value:
                max_value = abs(data[r][col])
                pivot_row = r  
        data[col], data[pivot_row] = data[pivot_row], data[col]
        if _is_close(data[col][col], 0, tol):
            return False
        for r in range(col + 1, n):
            factor = data[r][col] / data[col][col]
            for c in range(col, n):
                data[r][c] -= factor * data[col][c]
    return True


    