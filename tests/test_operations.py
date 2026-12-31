import unittest
from matrix import Matrix

class TestMatrixOperations(unittest.TestCase):
    def test_equality(self):
        A = Matrix([[1, 2], [1, 2]])
        A2 = Matrix([[1, 2], [1, 2]])
        self.assertTrue(A == A2)
        self.assertFalse(A != A2)

        A2[1, 1] = 1
        self.assertFalse(A == A2)
        self.assertTrue(A != A2)

        A3 = Matrix([[1, 2], [1, 2], [1, 2]])
        self.assertFalse(A == A3)
        self.assertTrue(A != A3)

        other = [[1, 2], [1, 2]]
        self.assertFalse(A == other)
        self.assertTrue(A != other)

    def test_negate(self):
        A = Matrix([[1, 2], [1, 2]])
        data = A.to_list()
        B = -A
        for r in range(A.rows):
            for c in range(A.cols):
                self.assertEqual(A[r, c], -B[r, c])
                self.assertEqual(A[r, c], data[r][c])

    def test_add(self):
        A = Matrix([[1, 2], [3, 4]])
        B = Matrix([[5, 6], [7, 8]])
        C = A + B
        self.assertEqual(C.shape, (2, 2))
        self.assertEqual(C.to_list(), [[6, 8], [10, 12]])
        C[0, 0] = 999
        self.assertEqual(A[0, 0], 1)
        self.assertEqual(B[0, 0], 5)

        R1 = Matrix([[1, 2, 3], [4, 5, 6]])
        R2 = Matrix([[6, 5, 4], [3, 2, 1]])
        self.assertEqual((R1 + R2).to_list(), [[7, 7, 7], [7, 7, 7]])

    def test_subtract(self):
        A = Matrix([[1, 2], [3, 4]])
        B = Matrix([[5, 6], [7, 8]])
        C = A - B
        self.assertEqual(C.to_list(), [[-4, -4], [-4, -4]])
        D = B - A
        self.assertEqual(D.to_list(), [[4, 4], [4, 4]])
        C[0, 0] = 999
        self.assertEqual(A[0, 0], 1)

    def test_add_sub_errors(self):
        A = Matrix([[1, 2], [3, 4]])
        B = Matrix([[1, 2], [1, 2], [1, 2]])
        with self.assertRaises(ValueError) as ctx:
            A + B
        self.assertIn("(2, 2)", str(ctx.exception))
        self.assertIn("(3, 2)", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            A - B
        self.assertIn("(2, 2)", str(ctx.exception))
        self.assertIn("(3, 2)", str(ctx.exception))

        with self.assertRaises(TypeError):
            A + 1

        with self.assertRaises(TypeError):
            A - [[1, 2], [3, 4]]

    def test_scalar_multiply(self):
        A = Matrix([[1, 2], [3, 4]])
        self.assertTrue(-0.5 * A == Matrix([[-0.5, -1.0], [-1.5, -2.0]]))
        self.assertTrue(A * -0.5 == Matrix([[-0.5, -1.0], [-1.5, -2.0]]))
        self.assertTrue(A * 0 == Matrix([[0, 0], [0, 0]]))
        A_data = A.to_list()
        B = 1 * A
        B[0, 0] = 999
        self.assertTrue(A == Matrix(A_data))

    def test_scalar_divide(self):
        A = Matrix([[1, 2], [3, 4]])
        self.assertEqual(A / 2, Matrix([[0.5, 1.0], [1.5, 2.0]]))

    def test_hadamard(self):
        A = Matrix([[1, 2], [3, 4]])
        B = Matrix([[5, 6], [7, 8]])
        self.assertEqual(A * B, Matrix([[5, 12], [21, 32]]))
        C = Matrix([[1, 2, 3], [4, 5, 6]])
        self.assertEqual(C * C, Matrix([[1, 4, 9], [16, 25, 36]]))

    def test_mul_div_type_errors(self):
        A = Matrix([[1, 2], [3, 4]])
        B = Matrix([[1, 2], [1, 2], [1, 2]])

        with self.assertRaises(TypeError):
            True * A

        with self.assertRaises(TypeError):
            A * True

        with self.assertRaises(TypeError):
            A * "x"

        with self.assertRaises(TypeError):
            A / B

        with self.assertRaises(TypeError):
            A / True

        with self.assertRaises(TypeError):
            2 / A

    def test_mul_div_value_and_zero_errors(self):
        A = Matrix([[1, 2], [3, 4]])
        C = Matrix([[1, 2, 3], [4, 5, 6]])

        with self.assertRaises(ValueError) as ctx:
            A * C
        self.assertIn("(2, 2)", str(ctx.exception))
        self.assertIn("(2, 3)", str(ctx.exception))

        with self.assertRaises(ZeroDivisionError):
            A / 0

        with self.assertRaises(ZeroDivisionError):
            A / 0.0

    def test_transpose(self):
        C = Matrix([[1, 2, 3], [4, 5, 6]])
        CT = C.T
        self.assertEqual(CT.shape, (3, 2))
        self.assertEqual(CT.to_list(), [[1, 4], [2, 5], [3, 6]])
        CT[0, 0] = 999
        self.assertEqual(C[0, 0], 1)

        # 单行与单列矩阵转置
        row_vec = Matrix([[1, 2, 3]])
        self.assertEqual(row_vec.T.shape, (3, 1))
        self.assertEqual(row_vec.T.to_list(), [[1], [2], [3]])

        col_vec = Matrix([[1], [2], [3]])
        self.assertEqual(col_vec.T.shape, (1, 3))
        self.assertEqual(col_vec.T.to_list(), [[1, 2, 3]])

    def test_matmul(self):
        A = Matrix([[1, 2], [3, 4]])
        B = Matrix([[5, 6], [7, 8]])
        AB = A @ B
        self.assertEqual(AB.shape, (2, 2))
        self.assertEqual(AB.to_list(), [[19, 22], [43, 50]])

        C = Matrix([[1, 2, 3], [4, 5, 6]])
        CCT = C @ C.T
        self.assertEqual(CCT.shape, (2, 2))
        self.assertEqual(CCT.to_list(), [[14, 32], [32, 77]])

        CTC = C.T @ C
        self.assertEqual(CTC.shape, (3, 3))
        self.assertEqual(CTC.to_list(), [[17, 22, 27], [22, 29, 36], [27, 36, 45]])

        # 非方阵乘法额外验收样例
        D = Matrix([[7, 8], [9, 10], [11, 12]])
        CD = C @ D
        self.assertEqual(CD.shape, (2, 2))
        self.assertEqual(CD.to_list(), [[58, 64], [139, 154]])

        CD[0, 0] = 999
        self.assertEqual(C[0, 0], 1)
        self.assertEqual(D[0, 0], 7)

    def test_mul_vs_matmul(self):
        A = Matrix([[1, 2], [3, 4]])
        B = Matrix([[5, 6], [7, 8]])
        self.assertEqual((A * B).to_list(), [[5, 12], [21, 32]])
        self.assertEqual((A @ B).to_list(), [[19, 22], [43, 50]])

        C = Matrix([[1, 2, 3], [4, 5, 6]])
        self.assertEqual((C * C).to_list(), [[1, 4, 9], [16, 25, 36]])
        with self.assertRaises(ValueError) as ctx:
            C @ C
        self.assertIn("(2, 3)", str(ctx.exception))

    def test_power(self):
        A = Matrix([[1, 2], [3, 4]])

        A0 = A ** 0
        self.assertEqual(A0.shape, (2, 2))
        self.assertEqual(A0.to_list(), [[1, 0], [0, 1]])

        A1 = A ** 1
        self.assertEqual(A1.to_list(), [[1, 2], [3, 4]])
        A1[0, 0] = 99
        self.assertEqual(A1[0, 0], 99)
        self.assertEqual(A[0, 0], 1)

        A2 = A ** 2
        self.assertEqual(A2.to_list(), [[7, 10], [15, 22]])
        self.assertEqual(A2.to_list(), (A @ A).to_list())

        A3 = A ** 3
        self.assertEqual(A3.to_list(), [[37, 54], [81, 118]])

    def test_matmul_and_power_errors(self):
        A = Matrix([[1, 2], [3, 4]])
        C = Matrix([[1, 2, 3], [4, 5, 6]])

        with self.assertRaises(ValueError) as ctx:
            A @ C.T
        self.assertIn("(2, 2)", str(ctx.exception))
        self.assertIn("(3, 2)", str(ctx.exception))

        with self.assertRaises(TypeError):
            A @ 2

        with self.assertRaises(TypeError):
            2 @ A

        with self.assertRaises(ValueError):
            C ** 2

        with self.assertRaises(ValueError):
            A ** -1

        with self.assertRaises(TypeError):
            A ** 2.0

        with self.assertRaises(TypeError):
            A ** True

        with self.assertRaises(TypeError):
            A ** "2"

    def test_one_by_one_operations(self):
        X = Matrix([[3]])
        Y = Matrix([[4]])
        self.assertEqual((-X).to_list(), [[-3]])
        self.assertEqual((X + Y).to_list(), [[7]])
        self.assertEqual((X - Y).to_list(), [[-1]])
        self.assertEqual((2 * X).to_list(), [[6]])
        self.assertEqual((X / 2).to_list(), [[1.5]])
        self.assertEqual((X * Y).to_list(), [[12]])
        self.assertEqual((X @ Y).to_list(), [[12]])
        self.assertEqual(X.T.to_list(), [[3]])
        self.assertEqual((X ** 0).to_list(), [[1]])
        self.assertEqual((X ** 3).to_list(), [[27]])

    def test_high_power_and_2x4_matmul(self):
        # 选做回顾：高次幂快速幂验证（[[1, 1], [0, 1]]^n = [[1, n], [0, 1]]）
        shear = Matrix([[1, 1], [0, 1]])
        self.assertEqual((shear ** 20).to_list(), [[1, 20], [0, 1]])
        self.assertEqual((shear ** 100).to_list(), [[1, 100], [0, 1]])

        # 选做回顾：2x3 @ 3x4 -> 2x4 非方阵乘法，检查行列尺寸不写反
        P = Matrix([[1, 2, 3], [4, 5, 6]])
        Q = Matrix([
            [1, 0, 2, -1],
            [0, 1, 1, 2],
            [3, -1, 0, 1],
        ])
        PQ = P @ Q
        self.assertEqual(PQ.shape, (2, 4))
        self.assertEqual(PQ.to_list(), [[10, -1, 4, 6], [22, -1, 13, 12]])


if __name__ == "__main__":
    unittest.main()




