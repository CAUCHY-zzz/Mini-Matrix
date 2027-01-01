
from .core import Matrix, identity, _validate_int
from . import operations
import math 


def _validate_tol(tol = 1e-9):
    if not operations._is_scalar(tol):
        raise TypeError("输入值必须为合法标量")
    if tol < 0 or (isinstance(tol, float) and not math.isfinite(tol)):
        raise ValueError("误差容限不能为负数或者是无穷")

def _is_close(x, y, tol = 1e-9):
    if tol == 0:
        return x == y
    return abs(x - y) <= tol


## Matrix properties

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
    return _square_close(a.T @ a, identity(a.rows), tol)

# 可逆矩阵
def is_invertible(a, tol = 1e-9):
    if not _check_square_and_tol(a, tol):
        return False
    # 复测修复（消元与尺度一致性）：直接复用 _ref_core / rank 的尺度感知高斯消元，
    # 避免重复实现消元逻辑，确保 is_invertible 与 rank、det、inverse 在大尺度矩阵（如 1e6 * P）上判定一致
    return rank(a, tol) == a.rows

# 迹
def trace(a):
    if not isinstance(a, Matrix):
        raise TypeError("输入必须为矩阵")
    if not a.is_square:
        raise ValueError("输入矩阵必须为方阵")
    data = a.to_list()
    tr = 0
    for r in range(a.rows):
        tr += data[r][r]
    return tr

# Frobenius 范数
def frobenius_norm(a):
    if not isinstance(a, Matrix):
        raise TypeError("输入必须为矩阵")
    data = a.to_list()
    # 复测修复（范数数值范围）：先按矩阵最大元素绝对值 scale 缩放后再求平方和开方，
    # 防止超大数（如 1e200）平方上溢为 inf/OverflowError，以及超小数（如 1e-200）平方下溢为 0.0
    scale = max(abs(val) for row in data for val in row)
    if scale == 0:
        return 0.0
    scaled_sum = 0.0
    for r in range(a.rows):
        for c in range(a.cols):
            scaled_sum += (data[r][c] / scale) ** 2
    return scale * math.sqrt(scaled_sum)

# 交换两行
def swap_rows(a, row1, row2):
    if not isinstance(a, Matrix):
        raise TypeError("输入必须为矩阵")
    _validate_int(row1, 'row1') 
    _validate_int(row2, 'row2')
    if row1 < 0 or row1 >= a.rows or row2 < 0 or row2 >= a.rows:
        raise IndexError("行索引超出范围")
    data = a.to_list()
    data[row1], data[row2] = data[row2], data[row1]
    return Matrix(data)

# 一行乘非零常数
def multiply_row(a, row, scalar):
    if not isinstance(a, Matrix):
        raise TypeError("输入必须为矩阵")
    _validate_int(row, 'row')
    if not operations._is_scalar(scalar):
        raise TypeError("标量必须为合法数值")
    if scalar == 0:
        raise ValueError("标量不能为零")
    if row < 0 or row >= a.rows:
        raise IndexError("行索引超出范围")
    data = a.to_list()
    data[row] = [data[row][c] * scalar for c in range(a.cols)]
    return Matrix(data)

# 一行加另一行的倍数
def add_multiple_of_row(a, source_row, target_row, scalar):
    if not isinstance(a, Matrix):
        raise TypeError("输入必须为矩阵")
    _validate_int(source_row, 'source_row')
    _validate_int(target_row, 'target_row')
    if not operations._is_scalar(scalar):
        raise TypeError("标量必须为合法数值")
    if source_row < 0 or source_row >= a.rows or target_row < 0 or target_row >= a.rows:
        raise IndexError("行索引超出范围")
    if source_row == target_row:
        raise ValueError("源行和目标行不能相同")
    data = a.to_list()
    for c in range(a.cols):
        data[target_row][c] += scalar * data[source_row][c]
    return Matrix(data)


## 行最简形式,并返回主元行数
def _ref_core(a, tol = 1e-9):
    if not isinstance(a, Matrix):
        raise TypeError("输入必须为矩阵")
    _validate_tol(tol)
    data = a.to_list()
    # 复测修复（消元与尺度）：根据矩阵最大元素绝对值 scale 计算尺度感知主元容限
    # tol == 0 时保持严格判零；tol > 0 时取 tol * max(1, scale)
    # 既能让 1e6 * P 等大尺度奇异矩阵的放大舍入残差被正确判零，又不影响 diag([1, 1e-9]) 与 diag([1e-6, 1e-6])
    scale = max(abs(val) for row in data for val in row)
    pivot_tol = 0 if tol == 0 else tol * max(1, scale)

    pivot_rows = 0
    pivot_cols = []
    swap_count = 0
    for col in range(a.cols):
        if pivot_rows == a.rows:
            break
        pivot_row = pivot_rows
        max_value = abs(data[pivot_row][col])
        for r in range(pivot_row, a.rows):
            if abs(data[r][col]) > max_value:
                max_value = abs(data[r][col])
                pivot_row = r
        if _is_close(max_value, 0, pivot_tol):
            for r in range(pivot_rows, a.rows):
                data[r][col] = 0
            continue
        if pivot_row != pivot_rows:
            swap_count += 1
        data[pivot_rows], data[pivot_row] = data[pivot_row], data[pivot_rows]
        pivot_cols.append(col)
        for r in range(pivot_rows + 1, a.rows):
            factor = data[r][col] / data[pivot_rows][col]
            data[r][col] = 0
            for c in range(col + 1, a.cols):
                data[r][c] -= factor * data[pivot_rows][c]
        pivot_rows += 1
    for r in range(a.rows):
        for c in range(a.cols):
            if data[r][c] == 0:
                data[r][c] = 0
    return data, pivot_cols, swap_count

# REF
def ref(a, tol =1e-9):
    data, _, _ = _ref_core(a, tol)
    return Matrix(data)

# 秩
def rank(a, tol = 1e-9):
    _, pivot_cols, _ = _ref_core(a, tol)
    return len(pivot_cols)

# RREF
def rref(a, tol =1e-9):
    if not isinstance(a, Matrix):
        raise TypeError("输入必须为矩阵")
    _validate_tol(tol)
    data, pivot_cols, _ = _ref_core(a, tol)
    for r in reversed(range(len(pivot_cols))):
        col = pivot_cols[r]
        pivot_value = data[r][col]
        for c in range(col, a.cols):
            data[r][c] /= pivot_value
        data[r][col] = 1
        for upper in range(r):
            factor = data[upper][col]
            data[upper][col] = 0
            for c in range(col + 1, a.cols):
                data[upper][c] -= factor * data[r][c]
    for r in range(a.rows):
        for c in range(a.cols):
            if data[r][c] == 0:
                data[r][c] = 0
    return Matrix(data)
        
# det
def det(a, tol = 1e-9):
    if not _check_square_and_tol(a, tol):
        raise ValueError("输入矩阵必须为方阵")
    data, pivot_cols, swap_count = _ref_core(a, tol)
    determinant = 1
    if len(pivot_cols) != a.rows:
        return 0
    for i in range(a.rows):
        determinant *= data[i][i]
    if swap_count % 2 != 0:
        determinant = -determinant
    return determinant

# inverse
def inverse(a, tol = 1e-9):
    if not _check_square_and_tol(a, tol):
        raise ValueError("输入矩阵必须为方阵")
    if not is_invertible(a, tol):
        raise ValueError("输入矩阵不可逆")
    data = a.to_list()
    for r in range(a.rows):
        data[r] += [1 if r == c else 0 for c in range(a.rows)]
    augmented_matrix = Matrix(data)
    rref_matrix = rref(augmented_matrix, tol)
    rref_data = rref_matrix.to_list()
    inverse_data = [row[a.cols:] for row in rref_data]
    return Matrix(inverse_data)

# 求解线性方程组
def solve_linear_system(A, b, tol =1e-9):
    if not isinstance(A, Matrix) or not isinstance(b, Matrix):
        raise TypeError("输入必须为矩阵")
    _validate_tol(tol)
    if A.rows != b.rows:
        raise ValueError(f"矩阵 A {A.shape}的行数必须与矩阵 b {b.shape}的行数相同")
    if b.cols != 1:
        raise ValueError(f"矩阵 b{b.shape} 必须为列向量（A的形状为{A.shape}）")

    A_rank = rank(A, tol)
    A_data = A.to_list()
    b_data = b.to_list()
    augmented_data = [A_data[i] + b_data[i] for i in range(A.rows)]
    augmented_matrix = Matrix(augmented_data)
    augmented_rank = rank(augmented_matrix, tol)

    if A_rank < augmented_rank:
        return {"status": "none"}
    if A_rank == augmented_rank == A.cols:
        rref_matrix = rref(augmented_matrix, tol)
        rref_data = rref_matrix.to_list()
        solution_data = [[rref_data[r][-1]] for r in range(A.cols)]
        return {"status": "unique", "solution": Matrix(solution_data)}
    if A_rank == augmented_rank < A.cols:
        _, pivot_cols, _ = _ref_core(augmented_matrix, tol)
        rref_matrix = rref(augmented_matrix, tol)
        rref_data = rref_matrix.to_list()
        pivot_vars = pivot_cols
        free_vars = [c for c in range(A.cols) if c not in pivot_vars]
        particular_solution = [rref_data[pivot_vars.index(i)][-1] if i in pivot_vars else 0 for i in range(A.cols)]
        particular_solution_matrix = Matrix([[val] for val in particular_solution])

        basis = []
        for fcol in free_vars:
            vec = [0] * A.cols
            vec[fcol] = 1
            for r, pcol in enumerate(pivot_vars):
                vec[pcol] = -rref_data[r][fcol]
                if vec[pcol] == 0:
                    vec[pcol] = 0
            vector_matrix = Matrix([[val] for val in vec])
            basis.append(vector_matrix)
        return {"status": "infinite", "particular_solution": particular_solution_matrix, "basis": basis}





    


    


