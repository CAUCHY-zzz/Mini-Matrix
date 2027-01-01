"""Mini Matrix 自定义异常体系。"""

class MatrixError(ValueError):
    """矩阵库业务异常基类。

    继承自内置 ValueError：
    - 既允许调用者按具体子类精准捕获（如 ShapeError、SingularMatrixError）；
    - 又兼容旧代码中直接 except ValueError 的捕获方式。
    """

class ShapeError(MatrixError):
    """矩阵形状或维度不满足运算要求时抛出。"""

class SingularMatrixError(MatrixError):
    """矩阵不可逆时抛出。"""