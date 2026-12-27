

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
    @property
    def rows(self):
        return self._rows

    @property
    def cols(self):
        return self._cols

    @property
    def shape(self):
        return (self._rows, self._cols)

    @property
    def size(self):
        return self._rows * self._cols

    @property
    def is_square(self):
        if self._rows == self._cols:
            return True
        else:
            return False
        
    
        



            


    def __str__(self):
        pass



