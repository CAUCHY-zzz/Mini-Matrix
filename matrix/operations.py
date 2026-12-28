from .core import Matrix, identity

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
        raise ValueError(f"两个矩阵形状不同，不能相加:{a.shape}和{b.shape}")
    a_data = a.to_list()
    b_data = b.to_list()
    new_data = [[a_data[r][c] + b_data[r][c] for c in range(a.cols)] for r in range(a.rows)]
    return Matrix(new_data)

# 减法
def subtract(a, b):
    if not isinstance(a, Matrix) or not isinstance(b, Matrix):
        raise TypeError("输入必须为矩阵")
    if a.shape != b.shape:
        raise ValueError(f"两个矩阵形状不同，不能相减:{a.shape}和{b.shape}")
    a_data = a.to_list()
    b_data = b.to_list()
    new_data = [[a_data[r][c] - b_data[r][c] for c in range(a.cols)] for r in range(a.rows)]
    return Matrix(new_data)
    


# 数乘
# 数除
# 对应元素相乘
# 转置
# 矩阵乘法
# 矩阵幂

