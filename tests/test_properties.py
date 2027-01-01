import math
import unittest
from matrix import Matrix, zeros, identity, diag
from matrix import linalg


ALL_PROPERTIES = (
    "is_zero",
    "is_identity",
    "is_diagonal",
    "is_upper_triangular",
    "is_lower_triangular",
    "is_symmetric",
    "is_skew_symmetric",
    "is_orthogonal",
    "is_invertible",
)


class TestMatrixProperties(unittest.TestCase):
    def _assert_properties(self, m, expected_true):
        expected_set = set(expected_true)
        for name in ALL_PROPERTIES:
            result = getattr(m, name)()
            self.assertIsInstance(result, bool)
            if name in expected_set:
                self.assertIs(result, True, f"期望 {m.to_list()} 满足 {name}")
            else:
                self.assertIs(result, False, f"期望 {m.to_list()} 不满足 {name}")

    def test_is_zero(self):
        self.assertIs(zeros(2, 3).is_zero(), True)
        self.assertIs(Matrix([[0]]).is_zero(), True)
        self.assertIs(Matrix([[0, 0], [0, 1e-10]]).is_zero(), True)
        self.assertIs(Matrix([[0, 0], [0, 1e-10]]).is_zero(tol=0), False)
        self.assertIs(Matrix([[0, 1], [0, 0]]).is_zero(), False)

    def test_is_identity(self):
        self.assertIs(identity(1).is_identity(), True)
        self.assertIs(identity(3).is_identity(), True)
        self.assertIs(Matrix([[1 + 1e-10, 0], [0, 1 - 1e-10]]).is_identity(), True)
        self.assertIs(Matrix([[1 + 1e-10, 0], [0, 1 - 1e-10]]).is_identity(tol=0), False)
        self.assertIs(Matrix([[1, 0], [0, 2]]).is_identity(), False)
        self.assertIs(Matrix([[1, 0, 0], [0, 1, 0]]).is_identity(), False)

    def test_is_diagonal(self):
        self.assertIs(diag([2, -1.5, 0]).is_diagonal(), True)
        self.assertIs(zeros(2, 2).is_diagonal(), True)
        self.assertIs(Matrix([[5]]).is_diagonal(), True)
        self.assertIs(Matrix([[1, 1e-10], [0, 2]]).is_diagonal(), True)
        self.assertIs(Matrix([[1, 0.1], [0, 2]]).is_diagonal(), False)
        self.assertIs(Matrix([[1, 0, 0], [0, 2, 0]]).is_diagonal(), False)

    def test_is_upper_triangular(self):
        self.assertIs(Matrix([[1, 2, 3], [0, 4, 5], [0, 0, 6]]).is_upper_triangular(), True)
        self.assertIs(Matrix([[1, 2], [1e-10, 3]]).is_upper_triangular(), True)
        self.assertIs(Matrix([[1, 2], [1e-10, 3]]).is_upper_triangular(tol=0), False)
        self.assertIs(Matrix([[1, 0], [2, 3]]).is_upper_triangular(), False)
        self.assertIs(Matrix([[1, 2, 3], [0, 4, 5]]).is_upper_triangular(), False)

    def test_is_lower_triangular(self):
        self.assertIs(Matrix([[1, 0, 0], [2, 3, 0], [4, 5, 0]]).is_lower_triangular(), True)
        self.assertIs(Matrix([[1, 1e-10], [2, 3]]).is_lower_triangular(), True)
        self.assertIs(Matrix([[1, 1e-10], [2, 3]]).is_lower_triangular(tol=0), False)
        self.assertIs(Matrix([[1, 2], [0, 3]]).is_lower_triangular(), False)
        self.assertIs(Matrix([[1, 0], [2, 3], [4, 5]]).is_lower_triangular(), False)

    def test_is_symmetric(self):
        self.assertIs(Matrix([[1, 2, 3], [2, 4, 5], [3, 5, 6]]).is_symmetric(), True)
        self.assertIs(Matrix([[1, 2], [2 + 1e-10, 3]]).is_symmetric(), True)
        self.assertIs(Matrix([[1, 2], [2 + 1e-10, 3]]).is_symmetric(tol=0), False)
        self.assertIs(Matrix([[1, 2], [3, 4]]).is_symmetric(), False)
        self.assertIs(Matrix([[1, 2, 3], [2, 4, 5]]).is_symmetric(), False)

    def test_is_skew_symmetric(self):
        self.assertIs(Matrix([[0, -2, 3], [2, 0, -4], [-3, 4, 0]]).is_skew_symmetric(), True)
        self.assertIs(zeros(2, 2).is_skew_symmetric(), True)
        # 主对角线非零时不是反对称矩阵
        self.assertIs(Matrix([[1, -2], [2, 0]]).is_skew_symmetric(), False)
        self.assertIs(Matrix([[0, 2], [2, 0]]).is_skew_symmetric(), False)
        self.assertIs(Matrix([[0, -2, 0], [2, 0, 0]]).is_skew_symmetric(), False)

    def test_is_orthogonal(self):
        self.assertIs(identity(3).is_orthogonal(), True)
        self.assertIs(Matrix([[0, 1], [1, 0]]).is_orthogonal(), True)
        self.assertIs(Matrix([[1, 0], [0, -1]]).is_orthogonal(), True)
        self.assertIs(Matrix([[1, 1], [0, 1]]).is_orthogonal(), False)
        self.assertIs(Matrix([[1, 0], [0, 1], [0, 0]]).is_orthogonal(), False)

    def test_is_invertible(self):
        self.assertIs(Matrix([[5]]).is_invertible(), True)
        self.assertIs(Matrix([[0]]).is_invertible(), False)
        self.assertIs(Matrix([[1, 2], [3, 4]]).is_invertible(), True)
        self.assertIs(Matrix([[1, 2], [2, 4]]).is_invertible(), False)
        self.assertIs(Matrix([[1, 2, 3], [4, 5, 6]]).is_invertible(), False)

    def test_reference_examples_a_to_j(self):
        cases = [
            # A
            (
                Matrix([[0, 0], [0, 0]]),
                ["is_zero", "is_diagonal", "is_upper_triangular", "is_lower_triangular", "is_symmetric", "is_skew_symmetric"],
            ),
            # B
            (
                Matrix([[1]]),
                ["is_identity", "is_diagonal", "is_upper_triangular", "is_lower_triangular", "is_symmetric", "is_orthogonal", "is_invertible"],
            ),
            # C
            (
                Matrix([[1, 0], [0, -1]]),
                ["is_diagonal", "is_upper_triangular", "is_lower_triangular", "is_symmetric", "is_orthogonal", "is_invertible"],
            ),
            # D
            (
                Matrix([[1, 2], [0, 3]]),
                ["is_upper_triangular", "is_invertible"],
            ),
            # E
            (
                Matrix([[0, -2], [2, 0]]),
                ["is_skew_symmetric", "is_invertible"],
            ),
            # F
            (
                Matrix([[0, 1], [1, 0]]),
                ["is_symmetric", "is_orthogonal", "is_invertible"],
            ),
            # G
            (
                Matrix([[1, 2], [2, 4]]),
                ["is_symmetric"],
            ),
            # H
            (
                Matrix([[0, 0, 0], [0, 0, 0]]),
                ["is_zero"],
            ),
            # I
            (
                Matrix([[1, 0], [0, 1], [0, 0]]),
                [],
            ),
            # J
            (
                Matrix([[1, 0, 0], [2, 3, 0], [4, 5, 0]]),
                ["is_lower_triangular"],
            ),
        ]
        for mat, expected_true in cases:
            self._assert_properties(mat, expected_true)

    def test_tolerance_boundary_experiment(self):
        # 重点实验 1：容限边界
        eps = Matrix([[1e-9]])
        zero = zeros(1, 1)
        self.assertIs(eps.is_zero(), True)
        self.assertIs(eps.is_zero(tol=0), False)
        self.assertIs(eps == zero, False)
        self.assertIs(eps != zero, True)

        # 略大于默认容限时应判为 False
        bigger = Matrix([[2e-9]])
        self.assertIs(bigger.is_zero(), False)
        self.assertIs(bigger.is_zero(tol=1e-8), True)

    def test_transpose_triangular_experiment(self):
        # 重点实验 2：转置与上下三角互换，原矩阵保持不变
        D = Matrix([[1, 2], [0, 3]])
        DT = D.T
        self.assertIs(DT.is_lower_triangular(), True)
        self.assertIs(DT.is_upper_triangular(), False)
        # 验证原矩阵未被修改
        self.assertEqual(D.shape, (2, 2))
        self.assertEqual(D.to_list(), [[1, 2], [0, 3]])
        self.assertIs(D.is_upper_triangular(), True)
        self.assertIs(D.is_lower_triangular(), False)

    def test_orthogonal_experiment(self):
        # 重点实验 3：列标准正交的非方阵不是正交矩阵 + 45° 旋转矩阵
        I_rect = Matrix([[1, 0], [0, 1], [0, 0]])
        self.assertEqual((I_rect.T @ I_rect).to_list(), [[1, 0], [0, 1]])
        self.assertIs(I_rect.is_orthogonal(), False)

        c = math.cos(math.pi / 4)
        s = math.sin(math.pi / 4)
        R = Matrix([[c, -s], [s, c]])
        self.assertIs(R.is_orthogonal(), True)

    def test_invertible_experiment(self):
        # 重点实验 4：主元换行、对角非零却奇异、三阶可逆与三阶奇异
        F = Matrix([[0, 1], [1, 0]])
        G = Matrix([[1, 2], [2, 4]])
        self.assertIs(F.is_invertible(), True)
        self.assertIs(G.is_invertible(), False)

        # 三阶可逆矩阵（含零主元位置，需要选主元）
        M3_inv = Matrix([[0, 2, 3], [1, 1, 4], [5, 6, 0]])
        self.assertIs(M3_inv.is_invertible(), True)

        # 验收矩阵（det = 1）
        A3_inv = Matrix([[1, 2, 3], [0, 1, 4], [5, 6, 0]])
        self.assertIs(A3_inv.is_invertible(), True)

        # 三阶奇异矩阵（行线性相关）
        M3_sing = Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        self.assertIs(M3_sing.is_invertible(), False)

    def test_invalid_tolerance(self):
        sq = Matrix([[1, 0], [0, 1]])
        rect = Matrix([[1, 0, 0], [0, 1, 0]])

        for mat in (sq, rect):
            for name in ALL_PROPERTIES:
                method = getattr(mat, name)
                for bad_val in (-1, -1e-9, float("inf"), float("-inf"), float("nan")):
                    with self.assertRaises(ValueError):
                        method(tol=bad_val)
                for bad_type in (True, False, "1e-9", None, [0]):
                    with self.assertRaises(TypeError):
                        method(tol=bad_type)

    def test_non_matrix_input_and_immutability(self):
        # 直接调用模块函数传入非 Matrix 应抛出 TypeError
        for name in ALL_PROPERTIES:
            func = getattr(linalg, name)
            with self.assertRaises(TypeError):
                func([[1, 0], [0, 1]])

        # 调用全部 9 项判断后，输入矩阵的形状与数值保持不变
        A = Matrix([[1, 2, 3], [0, 1, 4], [5, 6, 0]])
        before_shape = A.shape
        before_data = A.to_list()
        for name in ALL_PROPERTIES:
            getattr(A, name)()
        self.assertEqual(A.shape, before_shape)
        self.assertEqual(A.to_list(), before_data)

    def test_regression_orthogonal_definition(self):
        # 第四次作业复测 1：近似容限下 A.T @ A 与 A @ A.T 的偏差不同
        Q = Matrix([[0.8, -0.8], [0.7, 0.7]])
        self.assertIs(Q.is_orthogonal(tol=0.2), True)
        self.assertIs(Q.T.is_orthogonal(tol=0.2), False)

    def test_regression_large_int_tolerance(self):
        # 第四次作业复测 2：合法超大整数容限不应因转 float 而溢出
        Z = Matrix([[0]])
        self.assertIs(Z.is_zero(tol=10**400), True)

    def test_regression_zero_tol_exact_comparison(self):
        # 第四次作业复测 3：tol=0 时大整数与浮点数精确比较，与 A == A.T 一致
        M = Matrix([[0, 9007199254740993], [9007199254740992.0, 0]])
        self.assertIs(M == M.T, False)
        self.assertIs(M.is_symmetric(tol=0), False)


if __name__ == "__main__":
    unittest.main()
