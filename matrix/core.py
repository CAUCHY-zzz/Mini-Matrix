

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
    
    #只读属性
    #获取行数
    @property
    def rows(self):
        return self._rows
    #获取列数
    @property
    def cols(self):
        return self._cols
    #获取形状
    @property
    def shape(self):
        return (self._rows, self._cols)
    #获取元素总数
    @property
    def size(self):
        return self._rows * self._cols
    #判断方阵
    @property
    def is_square(self):
        if self._rows == self._cols:
            return True
        else:
            return False
    #复制矩阵
    def copy(self):
        return Matrix(self._data)
    #index校验
    def _validate_index(self, index):
        #索引类型
        if not isinstance(index, tuple):
            raise TypeError("索引类型错误")
        #index格式
        if len(index) != 2:
            raise TypeError("索引格式错误")
        row, col = index
        if isinstance(row, bool) == True or isinstance(col, bool) == True:
            raise TypeError("索引内数据类型错误")
        elif isinstance(row, int) == False or isinstance(col, int) == False:
            raise TypeError("索引内数据类型错误")
        #参数越界
        if row < 0 or row >= self._rows or col < 0 or col >= self._cols: 
            raise IndexError(f"索引{(row,col)}越界,矩阵形状为{self.shape}")
        return (row, col)
    #访问元素
    def __getitem__(self, index):
        row, col = self._validate_index(index)
        return self._data[row][col]
    #修改元素
    def __setitem__(self, index, value):
        correct_index = self._validate_index(index)
        if isinstance(value, bool) == True:
            raise TypeError("修改值类型错误")
        if isinstance(value, int) == False and isinstance(value, float) == False:
            raise TypeError("修改值类型错误")
        row, col = correct_index
        self._data[row][col] = value
    #打印矩阵
    def __str__(self):
        col_widths = []
        #每列最宽的字符数
        for c in range(self._cols):
            col_widths.append(max([len(str(self._data[r][c])) for r in range(self._rows)]))
        lines = []
        #打印
        for r in range(self._rows):
            parts = [str(self._data[r][c]).center(col_widths[c]) for c in range(self._cols)]
            row_str = " ".join(parts)
            line = f"[ {row_str} ]"
            lines.append(line)
        return "\n".join(lines)







