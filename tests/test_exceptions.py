import unittest

from matrix import (
    Matrix,
    MatrixError,
    ShapeError,
    SingularMatrixError,
    linalg,
)


class TestMatrixExceptions(unittest.TestCase):
    def test_exception_hierarchy_and_distinction(self):
        # 继承自 ValueError，同时两类具体异常彼此独立，可分别捕获
        self.assertTrue(issubclass(MatrixError, ValueError))
        self.assertTrue(issubclass(ShapeError, MatrixError))
        self.assertTrue(issubclass(SingularMatrixError, MatrixError))
        self.assertFalse(issubclass(ShapeError, SingularMatrixError))
        self.assertFalse(issubclass(SingularMatrixError, ShapeError))

        # 演示调用方可以按类型分别处理非方阵求逆与奇异矩阵求逆
        def try_inverse(mat):
            try:
                return mat.inverse()
            except SingularMatrixError:
                return "singular"
            except ShapeError:
                return "shape"

        self.assertEqual(try_inverse(Matrix([[1, 2], [2, 4]])), "singular")
        self.assertEqual(try_inverse(Matrix([[1, 2, 3], [4, 5, 6]])), "shape")

    def test_shape_error_binary_operations(self):
        A = Matrix([[1, 2], [3, 4]])
        B = Matrix([[1, 2, 3], [4, 5, 6]])
        a_before, b_before = A.to_list(), B.to_list()

        # 形状不同相加 / 相减 / 逐元素乘
        with self.assertRaises(ShapeError) as ctx:
            _ = A + B
        self.assertNotIsInstance(ctx.exception, SingularMatrixError)
        self.assertIn("加", str(ctx.exception))
        self.assertIn("(2, 2)", str(ctx.exception))
        self.assertIn("(2, 3)", str(ctx.exception))

        with self.assertRaises(ShapeError) as ctx:
            _ = A - B
        self.assertIn("减", str(ctx.exception))
        self.assertIn("(2, 2)", str(ctx.exception))
        self.assertIn("(2, 3)", str(ctx.exception))

        with self.assertRaises(ShapeError) as ctx:
            _ = A * B
        self.assertIn("乘", str(ctx.exception))
        self.assertIn("(2, 2)", str(ctx.exception))
        self.assertIn("(2, 3)", str(ctx.exception))

        # 2x3 与 2x2 做矩阵乘法
        with self.assertRaises(ShapeError) as ctx:
            _ = B @ A
        self.assertIn("乘", str(ctx.exception))
        self.assertIn("(2, 3)", str(ctx.exception))
        self.assertIn("(2, 2)", str(ctx.exception))

        # 失败后原矩阵不变
        self.assertEqual(A.to_list(), a_before)
        self.assertEqual(B.to_list(), b_before)

    def test_shape_error_square_and_solve_requirements(self):
        rect = Matrix([[1, 2, 3], [4, 5, 6]])
        rect_before = rect.to_list()

        # 非方阵求行列式 / 求逆 / 求迹 / 矩阵幂
        for fn in (
            lambda m: m.det(),
            lambda m: m.inverse(),
            lambda m: m.trace(),
            lambda m: m ** 2,
        ):
            with self.assertRaises(ShapeError) as ctx:
                fn(rect)
            self.assertNotIsInstance(ctx.exception, SingularMatrixError)
            self.assertIn("方阵", str(ctx.exception))
            self.assertIn("(2, 3)", str(ctx.exception))

        self.assertEqual(rect.to_list(), rect_before)

        # solve 维度不匹配也应抛出 ShapeError 并包含双方形状
        A = Matrix([[1, 2], [3, 4]])
        with self.assertRaises(ShapeError) as ctx:
            A.solve(Matrix([[1], [2], [3]]))
        self.assertIn("(2, 2)", str(ctx.exception))
        self.assertIn("(3, 1)", str(ctx.exception))

        with self.assertRaises(ShapeError) as ctx:
            A.solve(Matrix([[1, 2], [3, 4]]))
        self.assertIn("(2, 2)", str(ctx.exception))

    def test_singular_matrix_error_vs_det(self):
        singular_cases = [
            (Matrix([[0]]), "(1, 1)"),
            (Matrix([[1, 2], [2, 4]]), "(2, 2)"),
            (Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), "(3, 3)"),
        ]
        for mat, expected_shape in singular_cases:
            before = mat.to_list()
            # 同一奇异矩阵求行列式应返回 0，不抛异常
            self.assertEqual(mat.det(), 0)
            # 求逆应抛出 SingularMatrixError（且不是 ShapeError）
            with self.assertRaises(SingularMatrixError) as ctx:
                mat.inverse()
            self.assertNotIsInstance(ctx.exception, ShapeError)
            self.assertIn(expected_shape, str(ctx.exception))
            self.assertIn("不可逆", str(ctx.exception))
            self.assertEqual(mat.to_list(), before)

    def test_builtin_exceptions_preserved(self):
        A = Matrix([[1, 2], [3, 4]])
        before = A.to_list()

        # 元素越界与行号越界保留 IndexError
        with self.assertRaises(IndexError) as ctx:
            _ = A[2, 0]
        self.assertNotIsInstance(ctx.exception, MatrixError)

        with self.assertRaises(IndexError):
            A.swap_rows(0, 5)

        # 除以零保留 ZeroDivisionError
        with self.assertRaises(ZeroDivisionError) as ctx:
            _ = A / 0
        self.assertNotIsInstance(ctx.exception, MatrixError)

        # 类型错误保留 TypeError
        for bad_call in (
            lambda: A + 1,
            lambda: A @ "not_a_matrix",
            lambda: linalg.det([[1, 2], [3, 4]]),
            lambda: A[True, 0],
        ):
            with self.assertRaises(TypeError) as ctx:
                bad_call()
            self.assertNotIsInstance(ctx.exception, MatrixError)

        self.assertEqual(A.to_list(), before)


if __name__ == "__main__":
    unittest.main()
