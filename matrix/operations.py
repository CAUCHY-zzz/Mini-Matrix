from .core import Matrix, identity
from .exceptions import ShapeError

#判等
def equal(a, b):
    if not isinstance(b, Matrix):
        return False
    if a.shape != b.shape:
        return False
    for r in range(a.rows):
        for c in range(a.cols):
            if a[r, c] != b[r, c]:
                return False
    return True

# 取负
def negate(a):
    if not isinstance(a, Matrix):
        raise TypeError("输入必须为矩阵")
    data = a.to_list()
    for r in range(a.rows):
        for c in range(a.cols):
            data[r][c] = -data[r][c]
    return Matrix(data)
    
# 加法
def add(a, b):
    if not isinstance(a, Matrix) or not isinstance(b, Matrix):
        raise TypeError("输入必须为矩阵")
    if a.shape != b.shape:
        raise ShapeError(f"两个矩阵形状不同，不能相加:{a.shape}和{b.shape}")
    a_data = a.to_list()
    b_data = b.to_list()
    new_data = [[a_data[r][c] + b_data[r][c] for c in range(a.cols)] for r in range(a.rows)]
    return Matrix(new_data)

# 减法
def subtract(a, b):
    if not isinstance(a, Matrix) or not isinstance(b, Matrix):
        raise TypeError("输入必须为矩阵")
    if a.shape != b.shape:
        raise ShapeError(f"两个矩阵形状不同，不能相减:{a.shape}和{b.shape}")
    a_data = a.to_list()
    b_data = b.to_list()
    new_data = [[a_data[r][c] - b_data[r][c] for c in range(a.cols)] for r in range(a.rows)]
    return Matrix(new_data)

# 判断合法标量
def _is_scalar(val):
    if isinstance(val, bool):
        return False
    elif isinstance(val, int) or isinstance(val, float):
        return True
    else:
        return False   

# int 并且非bool
def _is_int_not_bool(val):
    if isinstance(val, bool):
        return False
    elif isinstance(val, int):
        return True
    else:
        return False  
    
# 数乘
def scalar_multiple(a, k):
    if not isinstance(a, Matrix) or not _is_scalar(k):
        raise TypeError("两项输入必须为矩阵和合法标量")
    a_data = a.to_list()
    new_data = [[a_data[r][c] * k for c in range(a.cols)] for r in range(a.rows)]
    return Matrix(new_data)

# 数除
def scalar_divide(a, k):
    if not isinstance(a, Matrix) or not _is_scalar(k):
        raise TypeError("两项输入必须为矩阵和合法标量")
    if k == 0:
        raise ZeroDivisionError("除数不能为零")
    a_data = a.to_list()
    new_data = [[a_data[r][c] / k for c in range(a.cols)] for r in range(a.rows)]
    return Matrix(new_data)

# 对应元素相乘
def hadamard(a, b):
    if not isinstance(a, Matrix) or not isinstance(b, Matrix):
        raise TypeError("输入必须全为矩阵")
    if a.shape != b.shape:
        raise ShapeError(f"两个矩阵形状不同，不能逐元素相乘:{a.shape}和{b.shape}")
    a_data = a.to_list()
    b_data = b.to_list()
    new_data = [[a_data[r][c] * b_data[r][c] for c in range(a.cols)] for r in range(a.rows)]
    return Matrix(new_data)

# 转置
def transpose(a):
    if not isinstance(a, Matrix):
        raise TypeError("输入必须全为矩阵")
    a_data = a.to_list()
    return Matrix([[a_data[r][c] for r in range(a.rows)] for c in range(a.cols)])

# 矩阵乘法
def matmul(a, b):
    if not isinstance(a, Matrix) or not isinstance(b, Matrix):
        raise TypeError("输入必须全为矩阵")
    if a.cols != b.rows:
        raise ShapeError(f"{a.shape}和{b.shape}形状的矩阵无法相乘")
    a_data = a.to_list()
    b_data = b.to_list()
    return Matrix([[sum(a_data[r][t] * b_data[t][c] for t in range(a.cols)) for c in range(b.cols)] for r in range(a.rows)])

# 矩阵幂
def power(a, n):
    if not isinstance(a, Matrix):
        raise TypeError("输入必须全为矩阵")
    if not _is_int_not_bool(n):
        raise TypeError("次数只能是整数")
    if n < 0:
        raise ValueError("指数不能为负数")
    if not a.is_square:
        raise ShapeError(f"输入的矩阵为{a.shape}不是方阵")

    match n:
        case 0:
            return identity(a.rows)
        case 1:
            return a.copy()
        case _:
            #矩阵快速幂
            result = identity(a.rows)
            base = a
            while n > 0:
                if n % 2 == 1:
                    result @= base
                n //= 2
                if n > 0:
                    base = base @ base
            return result 