import random

class Matrix:
    def __init__(self, data):
        # 检查外层data
        if not isinstance(data, list):
            raise TypeError("输入数据必须是列表")
        # data为空列表
        if len(data) == 0:
            raise ValueError("输入数据不能为空列表")
        # 逐行检查
        for row in data:
            if not isinstance(row, list):
                raise TypeError("输入数据必须是列表")
            # 空列表
            if len(row) == 0:
                raise ValueError("输入数据不能包含空列表")
            # 第一行长度
            standard = len(data[0])
            # 行长度不相等
            if len(row) != standard:
                raise ValueError("行长度不相等")
            # 判断 item 是 bool 或 不是 (int, float)
            for item in row:
                if isinstance(item, bool):
                    raise TypeError("输入数据类型出错")
                elif isinstance(item, int) == False and isinstance(item, float) == False:
                    raise TypeError("输入数据类型出错")
                
        self._data = [row.copy() for row in data]
        self._rows = len(self._data)
        self._cols = standard
    
    ## 只读属性
    # 获取行数
    @property
    def rows(self):
        return self._rows
    # 获取列数
    @property
    def cols(self):
        return self._cols
    # 获取形状
    @property
    def shape(self):
        return (self._rows, self._cols)
    # 获取元素总数
    @property
    def size(self):
        return self._rows * self._cols
    # 判断方阵
    @property
    def is_square(self):
        if self._rows == self._cols:
            return True
        else:
            return False
    # 复制矩阵
    def copy(self):
        return Matrix(self._data)
    # index校验
    def _validate_index(self, index):
        # 索引类型
        if not isinstance(index, tuple):
            raise TypeError("索引类型错误")
        # index格式
        if len(index) != 2:
            raise TypeError("索引格式错误")
        row, col = index
        if isinstance(row, bool) == True or isinstance(col, bool) == True:
            raise TypeError("索引内数据类型错误")
        elif isinstance(row, int) == False or isinstance(col, int) == False:
            raise TypeError("索引内数据类型错误")
        # 参数越界
        if row < 0 or row >= self._rows or col < 0 or col >= self._cols: 
            raise IndexError(f"索引{(row,col)}越界,矩阵形状为{self.shape}")
        return (row, col)
    # 访问元素
    def __getitem__(self, index):
        row, col = self._validate_index(index)
        return self._data[row][col]
    # 修改元素
    def __setitem__(self, index, value):
        correct_index = self._validate_index(index)
        if isinstance(value, bool) == True:
            raise TypeError("修改值类型错误")
        if isinstance(value, int) == False and isinstance(value, float) == False:
            raise TypeError("修改值类型错误")
        row, col = correct_index
        self._data[row][col] = value
    # 打印矩阵
    def __str__(self):
        col_widths = []
        # 每列最宽的字符数
        for c in range(self._cols):
            col_widths.append(max([len(str(self._data[r][c])) for r in range(self._rows)]))
        lines = []
        # 打印
        for r in range(self._rows):
            parts = [str(self._data[r][c]).center(col_widths[c]) for c in range(self._cols)]
            row_str = " ".join(parts)
            line = f"[ {row_str} ]"
            lines.append(line)
        return "\n".join(lines)




    ##基本运算

    #返回用于运算的列表，防止误改原矩阵
    def to_list(self):
        return [row.copy() for row in self._data]
    
    # 判等
    def __eq__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        from . import operations
        return operations.equal(self,other)

    def __ne__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        return not self.__eq__(other)
        
    # 取负
    def __neg__(self):
        from . import operations
        return operations.negate(self)

    # 加法
    def __add__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        from . import operations
        return operations.add(self, other)
    
    # 减法
    def __sub__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        from . import operations
        return operations.subtract(self, other)
    
    # 数乘和逐元素相乘
    def __mul__(self, other):
        from . import operations
        if operations._is_scalar(other):
            return operations.scalar_multiple(self, other)
        elif isinstance(other, Matrix):
            return operations.hadamard(self, other)
        else:
            return NotImplemented

    def __rmul__(self, other):
        from . import operations
        if operations._is_scalar(other):
            return operations.scalar_multiple(self, other)
        else:
            return NotImplemented
    
    # 数除
    def __truediv__(self, other):
        from . import operations
        if operations._is_scalar(other):
            return operations.scalar_divide(self, other)
        else:
            return NotImplemented

    # 转置
    @property
    def T(self):
        from . import operations
        return operations.transpose(self)

    # 矩阵乘法
    def __matmul__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        from . import operations
        return operations.matmul(self, other)
    
    # 矩阵幂
    def __pow__(self, other):
        from . import operations
        if not operations._is_int_not_bool(other):
            return NotImplemented
        else:
            return operations.power(self, other)


    ## 性质判断

    # 零矩阵
    def is_zero(self, tol = 1e-9):
        from . import linalg
        return linalg.is_zero(self, tol)
    
    # 单位矩阵
    def is_identity(self, tol = 1e-9):
        from . import linalg
        return linalg.is_identity(self, tol)
    
    # 对角矩阵
    def is_diagonal(self, tol = 1e-9):
        from . import linalg
        return linalg.is_diagonal(self, tol)
    
    # 上三角矩阵
    def is_upper_triangular(self, tol = 1e-9):
        from . import linalg
        return linalg.is_upper_triangular(self, tol)
    
    # 下三角矩阵
    def is_lower_triangular(self, tol = 1e-9):
        from . import linalg
        return linalg.is_lower_triangular(self, tol)
    
    # 对称矩阵
    def is_symmetric(self, tol = 1e-9):
        from . import linalg
        return linalg.is_symmetric(self, tol)
    
    # 反对称矩阵
    def is_skew_symmetric(self, tol = 1e-9):
        from . import linalg
        return linalg.is_skew_symmetric(self, tol)

    # 正交矩阵
    def is_orthogonal(self, tol = 1e-9):
        from . import linalg
        return linalg.is_orthogonal(self, tol)

    # 可逆矩阵
    def is_invertible(self, tol = 1e-9):
        from . import linalg
        return linalg.is_invertible(self, tol)


    # 迹
    def trace(self):
        from . import linalg
        return linalg.trace(self)

    # Frobenius 范数
    def frobenius_norm(self):
        from . import linalg
        return linalg.frobenius_norm(self)

    # 交换两行
    def swap_rows(self, row1, row2):
        from . import linalg
        return linalg.swap_rows(self, row1, row2)

    # 一行乘非零常数
    def multiply_row(self, row, scalar):
        from . import linalg
        return linalg.multiply_row(self, row, scalar)

    # 一行加另一行的倍数
    def add_multiple_of_row(self, source_row, target_row, scalar):
        from . import linalg
        return linalg.add_multiple_of_row(self, source_row, target_row, scalar)

    # REF
    def ref(self, tol = 1e-9):
        from . import linalg
        return linalg.ref(self, tol)

    # RREF
    def rref(self, tol = 1e-9):
        from . import linalg
        return linalg.rref(self, tol)

    # 秩
    def rank(self, tol = 1e-9):
        from . import linalg
        return linalg.rank(self, tol)

    # det
    def det(self, tol = 1e-9):
        from . import linalg
        return linalg.det(self, tol)

    # inverse
    def inverse(self, tol = 1e-9):
        from . import linalg
        return linalg.inverse(self, tol)

    # solve
    def solve(self, b, tol =1e-9):
        from . import linalg
        return linalg.solve_linear_system(self, b, tol)

    # 保存矩阵到文件（按扩展名支持 .txt / .csv / .json）
    def save(self, filepath):
        from . import file_io
        file_io.save_matrix(self, filepath)

    # 从文件加载矩阵（按扩展名支持 .txt / .csv / .json）
    @classmethod
    def load(cls, filepath):
        from . import file_io
        return file_io.load_matrix(filepath)
    

    
    
    


## 五种矩阵

# 内部辅助函数
# 只拦bool 接受int
def _validate_int(value,name):
    if isinstance(value, bool):
        raise TypeError(f"{name}不能是bool类型")
    elif not isinstance(value, int):
        raise TypeError(f"{name}必须是int类型")

# 拦非正整数
def _validate_positive_int(value,name):
    _validate_int(value,name)
    if value <= 0:
        raise ValueError(f"{name}不能<=0")

# 零矩阵
def zeros(rows,cols):
    _validate_positive_int(rows,'rows')
    _validate_positive_int(cols,'cols')
    data = [[0 for _ in range(cols)] for _ in range(rows)]
    return Matrix(data)

# 全一矩阵
def ones(rows,cols):
    _validate_positive_int(rows,'rows')
    _validate_positive_int(cols,'cols')
    data = [[1 for _ in range(cols)] for _ in range(rows)]
    return Matrix(data)

# 单位矩阵
def identity(orders):
    _validate_positive_int(orders,'orders')
    data = [[0 for _ in range(orders)] for _ in range(orders)]
    for i in range(orders):
        data[i][i] = 1
    return Matrix(data)

# 对角矩阵
def diag(data):
    if not isinstance(data, list):
        raise TypeError("请输入一维数字列表")
    if len(data) == 0:
        raise ValueError("一维数字列表不能为空")
    for d in data:
        if isinstance(d, bool):
            raise TypeError("不能为bool型")
        elif not isinstance(d, int) and not isinstance(d, float):
            raise TypeError("一维数字列表中只能出现int和float类型") 

    orders = len(data)
    matrix_data = [[0 for _ in range(orders)] for _ in range(orders)]
    for i in range(orders):
        matrix_data[i][i] = data[i]
    return Matrix(matrix_data)

# 随机整数矩阵
def randint(rows, cols, low, high):
    _validate_positive_int(rows,'rows')
    _validate_positive_int(cols,'cols')
    _validate_int(low,'low')
    _validate_int(high,'high')
    if low > high:
        raise ValueError("下界不能大于上界")
    
    data = [[random.randint(low,high) for _ in range(cols)] for _ in range(rows)]
    return Matrix(data)



    







