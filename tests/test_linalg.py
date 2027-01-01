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


if __name__ == "__main__":
    unittest.main()
