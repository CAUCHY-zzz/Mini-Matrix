import math
import unittest
from matrix import Matrix, zeros, diag, identity
from matrix import linalg


class TestMatrixLinalg(unittest.TestCase):
    def _assert_matrix_close(self, actual, expected_list, tol=1e-9):
        self.assertIsInstance(actual, Matrix)
        self.assertEqual(actual.shape, (len(expected_list), len(expected_list[0])))
        actual_list = actual.to_list()
        for r in range(actual.rows):
            for c in range(actual.cols):
                self.assertAlmostEqual(
                    actual_list[r][c],
                    expected_list[r][c],
                    delta=tol,
                    msg=f"位置 ({r}, {c}) 不匹配: 实际 {actual_list}, 预期 {expected_list}",
                )

    def _assert_valid_ref(self, ref_mat, expected_shape, expected_rank, tol=1e-9):
        self.assertIsInstance(ref_mat, Matrix)
        self.assertEqual(ref_mat.shape, expected_shape)
        data = ref_mat.to_list()

        seen_zero_row = False
        prev_pivot_col = -1
        nonzero_rows = 0

        for r in range(ref_mat.rows):
            pivot_col = None
            for c in range(ref_mat.cols):
                if abs(data[r][c]) > tol:
                    pivot_col = c
                    break
            if pivot_col is None:
                seen_zero_row = True
            else:
                self.assertFalse(seen_zero_row, f"REF 中零行不在最下方: {data}")
                self.assertGreater(pivot_col, prev_pivot_col, f"REF 主元未严格右移: {data}")
                for below in range(r + 1, ref_mat.rows):
                    self.assertLessEqual(
                        abs(data[below][pivot_col]),
                        tol,
                        f"REF 主元 ({r}, {pivot_col}) 下方非零: {data}",
                    )
                prev_pivot_col = pivot_col
                nonzero_rows += 1

        self.assertEqual(nonzero_rows, expected_rank)

    def test_trace_normal_and_errors(self):
        M = Matrix([[1, 2], [3, 4]])
        self.assertEqual(M.trace(), 5)

        A = Matrix([[1, 2, 3], [0, 1, 4], [5, 6, 0]])
        self.assertEqual(A.trace(), 2)

        S = Matrix([[-3.5]])
        self.assertEqual(S.trace(), -3.5)

        # 原矩阵未被修改
        self.assertEqual(M.to_list(), [[1, 2], [3, 4]])

        with self.assertRaises(ValueError):
            Matrix([[1, 2, 3], [4, 5, 6]]).trace()

        with self.assertRaises(TypeError):
            linalg.trace([[1, 2], [3, 4]])

    def test_frobenius_norm(self):
        M = Matrix([[1, 2], [3, 4]])
        self.assertAlmostEqual(M.frobenius_norm(), math.sqrt(30), delta=1e-12)

        R = Matrix([[3, 4, 0]])
        self.assertAlmostEqual(R.frobenius_norm(), 5.0, delta=1e-12)

        Z = zeros(2, 3)
        self.assertEqual(Z.frobenius_norm(), 0.0)

        S = Matrix([[-5]])
        self.assertAlmostEqual(S.frobenius_norm(), 5.0, delta=1e-12)

        self.assertEqual(M.to_list(), [[1, 2], [3, 4]])

        with self.assertRaises(TypeError):
            linalg.frobenius_norm([[1, 2], [3, 4]])

    def test_swap_rows_and_independence(self):
        M = Matrix([[1, 2], [3, 4]])
        swapped = M.swap_rows(0, 1)
        self.assertEqual(swapped.to_list(), [[3, 4], [1, 2]])
        self.assertEqual(M.to_list(), [[1, 2], [3, 4]])

        # 修改返回矩阵不影响原矩阵
        swapped[0, 0] = 99
        self.assertEqual(swapped[0, 0], 99)
        self.assertEqual(M[0, 0], 1)

        # 交换同一行应返回独立副本
        same = M.swap_rows(0, 0)
        self.assertEqual(same.to_list(), [[1, 2], [3, 4]])
        same[0, 0] = 77
        self.assertEqual(M[0, 0], 1)

        # 1x1 矩阵
        one = Matrix([[5]])
        self.assertEqual(one.swap_rows(0, 0).to_list(), [[5]])

    def test_multiply_row_and_independence(self):
        M = Matrix([[1, 2], [3, 4]])
        scaled = M.multiply_row(0, -0.5)
        self._assert_matrix_close(scaled, [[-0.5, -1.0], [3, 4]])
        self.assertEqual(M.to_list(), [[1, 2], [3, 4]])

        scaled[1, 1] = 88
        self.assertEqual(scaled[1, 1], 88)
        self.assertEqual(M[1, 1], 4)

        one = Matrix([[5]])
        self.assertEqual(one.multiply_row(0, 2).to_list(), [[10]])

    def test_add_multiple_of_row_and_independence(self):
        M = Matrix([[1, 2], [3, 4]])
        added = M.add_multiple_of_row(0, 1, -3)
        self.assertEqual(added.to_list(), [[1, 2], [0, -2]])
        self.assertEqual(M.to_list(), [[1, 2], [3, 4]])

        added[1, 0] = 66
        self.assertEqual(added[1, 0], 66)
        self.assertEqual(M[1, 0], 3)

        # 系数为 0 允许且返回独立新矩阵
        zero_factor = M.add_multiple_of_row(0, 1, 0)
        self.assertEqual(zero_factor.to_list(), [[1, 2], [3, 4]])
        zero_factor[0, 0] = 55
        self.assertEqual(M[0, 0], 1)

    def test_row_operations_errors(self):
        M = Matrix([[1, 2], [3, 4]])

        # 行号越界 -> IndexError
        for bad_idx in (-1, 2, 10):
            with self.assertRaises(IndexError):
                M.swap_rows(bad_idx, 0)
            with self.assertRaises(IndexError):
                M.swap_rows(0, bad_idx)
            with self.assertRaises(IndexError):
                M.multiply_row(bad_idx, 2)
            with self.assertRaises(IndexError):
                M.add_multiple_of_row(bad_idx, 0, 2)
            with self.assertRaises(IndexError):
                M.add_multiple_of_row(0, bad_idx, 2)

        # 非整数 / 布尔行号 -> TypeError
        for bad_type in (True, False, 0.0, "0", None):
            with self.assertRaises(TypeError):
                M.swap_rows(bad_type, 0)
            with self.assertRaises(TypeError):
                M.multiply_row(bad_type, 2)
            with self.assertRaises(TypeError):
                M.add_multiple_of_row(bad_type, 1, 2)
            with self.assertRaises(TypeError):
                M.add_multiple_of_row(0, bad_type, 2)

        # 非法系数 -> TypeError
        for bad_scalar in (True, False, "2", None):
            with self.assertRaises(TypeError):
                M.multiply_row(0, bad_scalar)
            with self.assertRaises(TypeError):
                M.add_multiple_of_row(0, 1, bad_scalar)

        # 乘 0 / 源行与目标行相同 -> ValueError
        with self.assertRaises(ValueError):
            M.multiply_row(0, 0)
        with self.assertRaises(ValueError):
            M.multiply_row(0, 0.0)
        with self.assertRaises(ValueError):
            M.add_multiple_of_row(1, 1, 2)

        # 非矩阵输入 -> TypeError
        with self.assertRaises(TypeError):
            linalg.swap_rows([[1, 2], [3, 4]], 0, 1)
        with self.assertRaises(TypeError):
            linalg.multiply_row([[1, 2], [3, 4]], 0, 2)
        with self.assertRaises(TypeError):
            linalg.add_multiple_of_row([[1, 2], [3, 4]], 0, 1, 2)

        # 失败调用不能修改原矩阵
        self.assertEqual(M.to_list(), [[1, 2], [3, 4]])

    def test_ref_structure_and_equivalence(self):
        cases = [
            (Matrix([[0, 2, 4, 2], [0, 1, 2, 1], [0, 0, 1, 3]]), 2),
            (Matrix([[0, 1], [0, 2], [1, 3]]), 2),
            (Matrix([[1, 2, 3], [2, 4, 6]]), 1),
            (Matrix([[1, 0, 2, 0], [0, 0, 0, 0], [0, 0, 0, 2]]), 2),
            (Matrix([[0, 0, 0]]), 0),
            (Matrix([[-2], [4]]), 1),
            (Matrix([[0, 1], [1, 0]]), 2),
            (Matrix([[1, 0, 2], [0, 1, 3]]), 2),  # 满秩宽矩阵
        ]
        for mat, expected_rank in cases:
            ref_mat = mat.ref()
            self._assert_valid_ref(ref_mat, mat.shape, expected_rank)
            # 行等价性检验：ref(A) 的 RREF 应与 A 的 RREF 相同
            self._assert_matrix_close(ref_mat.rref(), mat.rref().to_list())

    def test_rref_reference_examples_a_to_g(self):
        cases = [
            # A
            (
                Matrix([[0, 2, 4, 2], [0, 1, 2, 1], [0, 0, 1, 3]]),
                [[0, 1, 0, -5], [0, 0, 1, 3], [0, 0, 0, 0]],
            ),
            # B
            (
                Matrix([[0, 1], [0, 2], [1, 3]]),
                [[1, 0], [0, 1], [0, 0]],
            ),
            # C
            (
                Matrix([[1, 2, 3], [2, 4, 6]]),
                [[1, 2, 3], [0, 0, 0]],
            ),
            # D
            (
                Matrix([[1, 0, 2, 0], [0, 0, 0, 0], [0, 0, 0, 2]]),
                [[1, 0, 2, 0], [0, 0, 0, 1], [0, 0, 0, 0]],
            ),
            # E
            (
                Matrix([[0, 0, 0]]),
                [[0, 0, 0]],
            ),
            # F
            (
                Matrix([[-2], [4]]),
                [[1], [0]],
            ),
            # G
            (
                Matrix([[0, 1], [1, 0]]),
                [[1, 0], [0, 1]],
            ),
        ]
        for mat, expected_rref in cases:
            self._assert_matrix_close(mat.rref(), expected_rref)

    def test_rank_reference_examples_a_to_g(self):
        cases = [
            (Matrix([[0, 2, 4, 2], [0, 1, 2, 1], [0, 0, 1, 3]]), 2),
            (Matrix([[0, 1], [0, 2], [1, 3]]), 2),
            (Matrix([[1, 2, 3], [2, 4, 6]]), 1),
            (Matrix([[1, 0, 2, 0], [0, 0, 0, 0], [0, 0, 0, 2]]), 2),
            (Matrix([[0, 0, 0]]), 0),
            (Matrix([[-2], [4]]), 1),
            (Matrix([[0, 1], [1, 0]]), 2),
            (zeros(3, 4), 0),
            (identity(4), 4),
        ]
        for mat, expected_rank in cases:
            r = mat.rank()
            self.assertIsInstance(r, int)
            self.assertEqual(r, expected_rank)
            self.assertTrue(0 <= r <= min(mat.rows, mat.cols))

    def test_rref_idempotence(self):
        matrices = [
            Matrix([[0, 2, 4, 2], [0, 1, 2, 1], [0, 0, 1, 3]]),
            Matrix([[0, 1], [0, 2], [1, 3]]),
            Matrix([[1, 2, 3], [2, 4, 6]]),
            Matrix([[1.5, -0.5, 2.0], [3.0, 1.0, 4.0]]),
        ]
        for mat in matrices:
            once = mat.rref()
            twice = once.rref()
            self._assert_matrix_close(twice, once.to_list())

    def test_row_operations_preserve_rank(self):
        # 含相关行的矩阵：第 1 行是第 0 行的 2 倍，真实秩为 2
        A = Matrix([[1, 2, 3], [2, 4, 6], [1, 0, 1]])
        base_rank = A.rank()
        base_rref = A.rref().to_list()
        self.assertEqual(base_rank, 2)

        A_swap = A.swap_rows(0, 2)
        A_scale = A.multiply_row(1, -2.5)
        A_add = A.add_multiple_of_row(2, 0, 4)
        A_chain = A.swap_rows(0, 1).multiply_row(2, 3).add_multiple_of_row(0, 2, -0.5)

        for transformed in (A_swap, A_scale, A_add, A_chain):
            self.assertEqual(transformed.rank(), base_rank)
            self._assert_matrix_close(transformed.rref(), base_rref)

    def test_rank_consistent_with_is_invertible(self):
        squares = [
            Matrix([[5]]),
            Matrix([[0]]),
            Matrix([[0, 1], [1, 0]]),
            Matrix([[1, 2], [2, 4]]),
            Matrix([[1, 2, 3], [0, 1, 4], [5, 6, 0]]),
            Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
        ]
        for mat in squares:
            self.assertEqual(mat.rank() == mat.rows, mat.is_invertible())

    def test_tolerance_experiment(self):
        # 容限实验：diag([1, 1e-9]) 在默认容限下数值秩为 1，容限为 0 时为 2
        D = diag([1, 1e-9])
        self.assertEqual(D.rank(), 1)
        self._assert_matrix_close(D.rref(), [[1, 0], [0, 0]])
        self.assertIs(D.is_invertible(), False)

        self.assertEqual(D.rank(tol=0), 2)
        self._assert_matrix_close(D.rref(tol=0), [[1, 0], [0, 1]])
        self.assertIs(D.is_invertible(tol=0), True)

    def test_one_by_one_ref_rref_rank(self):
        M1 = Matrix([[5]])
        self.assertEqual(M1.ref().to_list(), [[5]])
        self.assertEqual(M1.rref().to_list(), [[1]])
        self.assertEqual(M1.rank(), 1)

        M2 = Matrix([[-2.5]])
        self.assertEqual(M2.rref().to_list(), [[1]])
        self.assertEqual(M2.rank(), 1)

        M0 = Matrix([[0]])
        self.assertEqual(M0.ref().to_list(), [[0]])
        self.assertEqual(M0.rref().to_list(), [[0]])
        self.assertEqual(M0.rank(), 0)

    def test_single_row_and_single_col(self):
        row = Matrix([[0, 2, 4]])
        self.assertEqual(row.rank(), 1)
        self._assert_matrix_close(row.rref(), [[0, 1, 2]])

        col = Matrix([[0], [0], [3]])
        self.assertEqual(col.rank(), 1)
        self._assert_matrix_close(col.rref(), [[1], [0], [0]])

        zero_col = Matrix([[0], [0]])
        self.assertEqual(zero_col.rank(), 0)
        self._assert_matrix_close(zero_col.rref(), [[0], [0]])

    def test_ref_rref_independence_and_immutability(self):
        A = Matrix([[0, 2, 4, 2], [0, 1, 2, 1], [0, 0, 1, 3]])
        before = A.to_list()

        ref_mat = A.ref()
        rref_mat = A.rref()
        _ = A.rank()

        ref_mat[0, 0] = 99
        rref_mat[0, 0] = 88
        self.assertEqual(ref_mat[0, 0], 99)
        self.assertEqual(rref_mat[0, 0], 88)
        self.assertEqual(A.shape, (3, 4))
        self.assertEqual(A.to_list(), before)

    def test_ref_rref_rank_invalid_inputs(self):
        A = Matrix([[1, 2], [3, 4]])

        for name in ("ref", "rref", "rank"):
            method = getattr(A, name)
            for bad_val in (-1, -1e-9, float("inf"), float("-inf"), float("nan")):
                with self.assertRaises(ValueError):
                    method(tol=bad_val)
            for bad_type in (True, False, "1e-9", None):
                with self.assertRaises(TypeError):
                    method(tol=bad_type)

            func = getattr(linalg, name)
            with self.assertRaises(TypeError):
                func([[1, 2], [3, 4]])

    def test_free_column_small_value_preserved(self):
        # 自由列中合法的小值在宽容限下不应被无故抹零，保持行等价性
        M = Matrix([[1, 0.2]])
        self._assert_matrix_close(M.ref(tol=0.5), [[1, 0.2]], tol=1e-12)
        self._assert_matrix_close(M.rref(tol=0.5), [[1, 0.2]], tol=1e-12)

    # ===== 第六次作业：复测 + 行列式 + 逆矩阵 + 线性方程组 =====

    def _assert_basis_independent(self, basis):
        # 将若干 n×1 列向量拼成 n×k 矩阵，验证其秩等于 k（线性无关）
        n = basis[0].rows
        k = len(basis)
        cols_data = [v.to_list() for v in basis]
        combined = Matrix([[cols_data[j][i][0] for j in range(k)] for i in range(n)])
        self.assertEqual(combined.rank(), k)

    def test_regression_scale_elimination_P_and_1e6P(self):
        # 第五次作业复测 1：P 与 10^6 * P 均应判为秩 1、不可逆、行列式为 0、求逆报错
        P = Matrix([[7, 21], [25, 75]])
        P_big = (10**6) * P
        for mat in (P, P_big):
            self.assertEqual(mat.rank(), 1)
            self.assertIs(mat.is_invertible(), False)
            self.assertEqual(mat.det(), 0)
            with self.assertRaises(ValueError):
                mat.inverse()

        # 同时确认对角矩阵容限实验依然通过（没有靠盲目调大全局容限作弊）
        D = diag([1, 1e-9])
        self.assertEqual(D.rank(), 1)
        self.assertEqual(D.rank(tol=0), 2)

    def test_regression_frobenius_norm_extreme_scale(self):
        # 第五次作业复测 2：1e200 不上溢，1e-200 不下溢为 0，并按相对误差校验
        big = Matrix([[1e200]])
        big_norm = big.frobenius_norm()
        self.assertTrue(math.isfinite(big_norm))
        self.assertLess(abs(big_norm - 1e200) / 1e200, 1e-12)

        small = Matrix([[1e-200]])
        small_norm = small.frobenius_norm()
        self.assertGreater(small_norm, 0.0)
        self.assertLess(abs(small_norm - 1e-200) / 1e-200, 1e-12)

    def test_det_reference_table(self):
        cases = [
            (Matrix([[-4]]), -4.0, 1e-12),
            (Matrix([[0, 1], [1, 0]]), -1.0, 1e-12),
            (Matrix([[4, 7], [2, 6]]), 10.0, 1e-12),
            (Matrix([[1, 2], [2, 4]]), 0.0, 1e-12),
            (Matrix([[1, 2, 3], [0, 1, 4], [5, 6, 0]]), 1.0, 1e-9),
        ]
        for mat, expected, tol in cases:
            self.assertAlmostEqual(mat.det(), expected, delta=tol)

        # 主元明显大于容限但行列式很小（1e-12）的情形，不应误判为 0
        tiny = Matrix([[1e-6, 0], [0, 1e-6]])
        d = tiny.det()
        self.assertNotEqual(d, 0)
        self.assertLess(abs(d - 1e-12) / 1e-12, 1e-9)

    def test_det_row_operation_properties(self):
        A = Matrix([[2, 1, 3], [1, 0, 2], [4, 1, 8]])
        base_det = A.det()
        self.assertAlmostEqual(base_det, -1.0, delta=1e-9)

        # 交换两行变号
        self.assertAlmostEqual(A.swap_rows(0, 2).det(), -base_det, delta=1e-9)
        # 一行乘常数 k，行列式乘 k
        self.assertAlmostEqual(A.multiply_row(1, -3.5).det(), -3.5 * base_det, delta=1e-9)
        # 行倍加不改变行列式
        self.assertAlmostEqual(A.add_multiple_of_row(0, 2, 5).det(), base_det, delta=1e-9)

    def test_det_errors_and_immutability(self):
        A = Matrix([[1, 2, 3], [0, 1, 4], [5, 6, 0]])
        before = A.to_list()
        _ = A.det()
        self.assertEqual(A.to_list(), before)

        with self.assertRaises(ValueError):
            Matrix([[1, 2, 3], [4, 5, 6]]).det()
        with self.assertRaises(ValueError):
            A.det(tol=-1)
        with self.assertRaises(TypeError):
            A.det(tol=True)
        with self.assertRaises(TypeError):
            linalg.det([[1, 2], [3, 4]])

    def test_inverse_reference_table(self):
        cases = [
            (Matrix([[-4]]), [[-0.25]], 1e-12),
            (Matrix([[0, 1], [1, 0]]), [[0, 1], [1, 0]], 1e-12),
            (Matrix([[4, 7], [2, 6]]), [[0.6, -0.7], [-0.2, 0.4]], 1e-12),
            (
                Matrix([[1, 2, 3], [0, 1, 4], [5, 6, 0]]),
                [[-24, 18, 5], [20, -15, -4], [-5, 4, 1]],
                1e-9,
            ),
            (Matrix([[1e-6, 0], [0, 1e-6]]), [[1e6, 0], [0, 1e6]], 1e-3),
        ]
        for mat, expected_inv, tol in cases:
            inv = mat.inverse()
            self._assert_matrix_close(inv, expected_inv, tol=tol)
            eye = identity(mat.rows).to_list()
            self._assert_matrix_close(mat @ inv, eye, tol=1e-9)
            self._assert_matrix_close(inv @ mat, eye, tol=1e-9)

    def test_inverse_independence_and_immutability(self):
        F = Matrix([[0, 1], [1, 0]])
        inv_F = F.inverse()
        self.assertIsNot(inv_F, F)
        inv_F[0, 0] = 99
        self.assertEqual(inv_F[0, 0], 99)
        self.assertEqual(F.to_list(), [[0, 1], [1, 0]])

    def test_inverse_errors(self):
        for singular in (
            Matrix([[0]]),
            Matrix([[1, 2], [2, 4]]),
            Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
        ):
            before = singular.to_list()
            with self.assertRaises(ValueError):
                singular.inverse()
            self.assertEqual(singular.to_list(), before)

        with self.assertRaises(ValueError):
            Matrix([[1, 2, 3], [4, 5, 6]]).inverse()
        with self.assertRaises(ValueError):
            identity(2).inverse(tol=float("nan"))
        with self.assertRaises(TypeError):
            identity(2).inverse(tol=False)
        with self.assertRaises(TypeError):
            linalg.inverse([[1, 0], [0, 1]])

    def test_det_and_inverse_math_identities(self):
        A = Matrix([[1, 2], [3, 4]])
        B = Matrix([[2, 0], [1, 3]])
        # det(AB) = det(A) * det(B)
        self.assertAlmostEqual((A @ B).det(), A.det() * B.det(), delta=1e-9)
        # (AB)^(-1) = B^(-1) A^(-1)
        self._assert_matrix_close((A @ B).inverse(), (B.inverse() @ A.inverse()).to_list(), tol=1e-9)

    def test_det_and_inverse_4x4_pivoting(self):
        # 需要多次换行的 4 阶矩阵，手算 det = -24
        M = Matrix([
            [0, 1, 0, 0],
            [0, 0, 2, 0],
            [0, 0, 0, 3],
            [4, 0, 0, 0],
        ])
        self.assertAlmostEqual(M.det(), -24.0, delta=1e-9)
        inv = M.inverse()
        expected_inv = [
            [0, 0, 0, 0.25],
            [1, 0, 0, 0],
            [0, 0.5, 0, 0],
            [0, 0, 1 / 3, 0],
        ]
        self._assert_matrix_close(inv, expected_inv, tol=1e-9)
        self._assert_matrix_close(M @ inv, identity(4).to_list(), tol=1e-9)

    def test_solve_unique_square_sample_a(self):
        A = Matrix([[1, 2, 3], [0, 1, 4], [5, 6, 0]])
        b = Matrix([[6], [10], [-7]])
        res = A.solve(b)
        self.assertEqual(res["status"], "unique")
        x = res["solution"]
        self.assertEqual(x.shape, (3, 1))
        self._assert_matrix_close(x, [[1], [-2], [3]], tol=1e-9)
        self._assert_matrix_close(A @ x, b.to_list(), tol=1e-9)

    def test_solve_unique_overdetermined_sample_b(self):
        A = Matrix([[1, 0], [0, 1], [1, 1]])
        b = Matrix([[2], [-1], [1]])
        res = A.solve(b)
        self.assertEqual(res["status"], "unique")
        x = res["solution"]
        self.assertEqual(x.shape, (2, 1))
        self._assert_matrix_close(x, [[2], [-1]], tol=1e-9)
        self._assert_matrix_close(A @ x, b.to_list(), tol=1e-9)

    def test_solve_inconsistent_samples_c_e_h(self):
        cases = [
            # C: 超定无解
            (Matrix([[1, 0], [0, 1], [1, 1]]), Matrix([[2], [-1], [2]])),
            # E: 奇异无解
            (Matrix([[1, 2], [2, 4]]), Matrix([[3], [7]])),
            # H: 零矩阵非零右端
            (Matrix([[0, 0], [0, 0]]), Matrix([[0], [1]])),
        ]
        for A, b in cases:
            res = A.solve(b)
            self.assertEqual(res["status"], "none")
            self.assertNotIn("solution", res)
            self.assertNotIn("particular_solution", res)

    def test_solve_infinite_sample_d(self):
        A = Matrix([[1, 2], [2, 4]])
        b = Matrix([[3], [6]])
        res = A.solve(b)
        self.assertEqual(res["status"], "infinite")
        xp = res["particular_solution"]
        basis = res["basis"]
        self.assertEqual(xp.shape, (2, 1))
        self.assertEqual(len(basis), 1)
        self._assert_matrix_close(A @ xp, b.to_list(), tol=1e-9)
        self._assert_matrix_close(A @ basis[0], [[0], [0]], tol=1e-9)
        self._assert_basis_independent(basis)

    def test_solve_infinite_sample_f_and_linear_combination_experiment(self):
        # 样例 F + 重点实验：第 0 列全零，检验特解、基础解系及两组线性组合代回原方程
        A = Matrix([[0, 2, 4, 2], [0, 1, 2, 1], [0, 0, 1, 3]])
        b = Matrix([[6], [3], [1]])
        res = A.solve(b)
        self.assertEqual(res["status"], "infinite")
        xp = res["particular_solution"]
        basis = res["basis"]

        self.assertEqual(xp.shape, (4, 1))
        self.assertEqual(len(basis), 2)
        self._assert_matrix_close(A @ xp, b.to_list(), tol=1e-9)
        for v in basis:
            self.assertEqual(v.shape, (4, 1))
            self._assert_matrix_close(A @ v, [[0], [0], [0]], tol=1e-9)
        self._assert_basis_independent(basis)

        # 重点实验：取两组不同系数构造两个通解，分别代回原方程验证 Ax ≈ b
        x1 = xp + 2 * basis[0] - 3 * basis[1]
        x2 = xp - 1.5 * basis[0] + 4 * basis[1]
        self._assert_matrix_close(A @ x1, b.to_list(), tol=1e-9)
        self._assert_matrix_close(A @ x2, b.to_list(), tol=1e-9)

    def test_solve_infinite_zero_matrix_sample_g(self):
        A = zeros(2, 2)
        b = zeros(2, 1)
        res = A.solve(b)
        self.assertEqual(res["status"], "infinite")
        xp = res["particular_solution"]
        basis = res["basis"]
        self.assertEqual(len(basis), 2)
        self._assert_matrix_close(A @ xp, [[0], [0]], tol=1e-9)
        for v in basis:
            self._assert_matrix_close(A @ v, [[0], [0]], tol=1e-9)
        self._assert_basis_independent(basis)

    def test_solve_one_by_one(self):
        res_u = Matrix([[4]]).solve(Matrix([[8]]))
        self.assertEqual(res_u["status"], "unique")
        self._assert_matrix_close(res_u["solution"], [[2]], tol=1e-12)

        res_inf = Matrix([[0]]).solve(Matrix([[0]]))
        self.assertEqual(res_inf["status"], "infinite")
        self.assertEqual(len(res_inf["basis"]), 1)
        self._assert_basis_independent(res_inf["basis"])

        res_none = Matrix([[0]]).solve(Matrix([[1]]))
        self.assertEqual(res_none["status"], "none")

    def test_solve_tolerance_behavior(self):
        D = diag([1, 1e-9])
        b_small = Matrix([[1], [1e-9]])
        # tol=0 精确判定满秩唯一解
        res_exact = D.solve(b_small, tol=0)
        self.assertEqual(res_exact["status"], "unique")
        self._assert_matrix_close(res_exact["solution"], [[1], [1]], tol=1e-9)

        # 默认 tol=1e-9 下第二行被视作零行，若右端显著非零则无解
        b_bad = Matrix([[1], [1]])
        self.assertEqual(D.solve(b_bad)["status"], "none")

    def test_solve_independence_and_immutability(self):
        A = Matrix([[0, 2, 4, 2], [0, 1, 2, 1], [0, 0, 1, 3]])
        b = Matrix([[6], [3], [1]])
        a_before = A.to_list()
        b_before = b.to_list()

        res = A.solve(b)
        xp = res["particular_solution"]
        v0, v1 = res["basis"]
        v1_before = v1.to_list()

        xp[0, 0] = 999
        v0[0, 0] = -888
        self.assertEqual(xp[0, 0], 999)
        self.assertEqual(v0[0, 0], -888)
        self.assertEqual(v1.to_list(), v1_before)
        self.assertEqual(A.to_list(), a_before)
        self.assertEqual(b.to_list(), b_before)

    def test_solve_invalid_inputs(self):
        A = Matrix([[1, 2], [3, 4]])
        b_ok = Matrix([[1], [2]])

        # 行数不符 -> ValueError 且包含 A 和 b 的形状
        with self.assertRaises(ValueError) as ctx:
            A.solve(Matrix([[1], [2], [3]]))
        self.assertIn("(2, 2)", str(ctx.exception))
        self.assertIn("(3, 1)", str(ctx.exception))

        # b 不是列向量 -> ValueError 且包含 A 和 b 的形状
        with self.assertRaises(ValueError) as ctx:
            A.solve(Matrix([[1, 2], [3, 4]]))
        self.assertIn("(2, 2)", str(ctx.exception))

        # 非 Matrix 输入 -> TypeError
        with self.assertRaises(TypeError):
            A.solve([[1], [2]])
        with self.assertRaises(TypeError):
            linalg.solve_linear_system([[1, 2], [3, 4]], b_ok)

        # 非法容限
        with self.assertRaises(ValueError):
            A.solve(b_ok, tol=-1e-9)
        with self.assertRaises(TypeError):
            A.solve(b_ok, tol=True)

        # 异常后输入保持不变
        self.assertEqual(A.to_list(), [[1, 2], [3, 4]])
        self.assertEqual(b_ok.to_list(), [[1], [2]])

    # ==========================================================
    # 第七次作业：第六次作业复测（大常数右端 b = 10^10 的 4 个回归测试）
    # ==========================================================

    def test_solve_large_rhs_unique_1x1(self):
        B = 10**10
        A = Matrix([[1]])
        b = Matrix([[B]])
        a_before, b_before = A.to_list(), b.to_list()

        res = A.solve(b)
        self.assertIsInstance(res, dict)
        self.assertEqual(res["status"], "unique")
        x = res["solution"]
        self.assertEqual(x.shape, (1, 1))
        self._assert_matrix_close(x, [[B]], tol=1e-6)
        self._assert_matrix_close(A @ x, b.to_list(), tol=1e-6)
        self.assertEqual(A.to_list(), a_before)
        self.assertEqual(b.to_list(), b_before)

    def test_solve_large_rhs_unique_identity_2x2(self):
        B = 10**10
        A = identity(2)
        b = Matrix([[B], [1]])
        a_before, b_before = A.to_list(), b.to_list()

        res = A.solve(b)
        self.assertIsInstance(res, dict)
        self.assertEqual(res["status"], "unique")
        x = res["solution"]
        self.assertEqual(x.shape, (2, 1))
        self._assert_matrix_close(x, [[B], [1]], tol=1e-6)
        self._assert_matrix_close(A @ x, b.to_list(), tol=1e-6)
        self.assertEqual(A.to_list(), a_before)
        self.assertEqual(b.to_list(), b_before)

    def test_solve_large_rhs_infinite_1x2(self):
        B = 10**10
        A = Matrix([[1, 0]])
        b = Matrix([[B]])
        a_before, b_before = A.to_list(), b.to_list()

        res = A.solve(b)
        self.assertIsInstance(res, dict)
        self.assertEqual(res["status"], "infinite")
        xp = res["particular_solution"]
        basis = res["basis"]
        self.assertEqual(xp.shape, (2, 1))
        self.assertEqual(len(basis), 1)
        self.assertEqual(basis[0].shape, (2, 1))
        self._assert_matrix_close(A @ xp, b.to_list(), tol=1e-6)
        self._assert_matrix_close(A @ basis[0], [[0]], tol=1e-9)
        self._assert_basis_independent(basis)
        # 代回通解组合，确认 x1 = B, x2 自由
        self._assert_matrix_close(A @ (xp + 7 * basis[0]), b.to_list(), tol=1e-6)
        self.assertEqual(A.to_list(), a_before)
        self.assertEqual(b.to_list(), b_before)

    def test_solve_large_rhs_inconsistent_2x1(self):
        B = 10**10
        A = Matrix([[1], [1]])
        b = Matrix([[B], [B + 1]])
        a_before, b_before = A.to_list(), b.to_list()

        res = A.solve(b)
        self.assertIsInstance(res, dict)
        self.assertEqual(res["status"], "none")
        self.assertNotIn("solution", res)
        self.assertNotIn("particular_solution", res)
        self.assertEqual(A.to_list(), a_before)
        self.assertEqual(b.to_list(), b_before)


if __name__ == "__main__":
    unittest.main()
