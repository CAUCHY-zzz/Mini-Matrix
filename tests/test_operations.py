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
        C_data = [[6, 8], [10, 12]]
        self.assertEqual(C._data, C_data)

    def test_subtract(self):
        A = Matrix([[1, 2], [3, 4]])
        B = Matrix([[5, 6], [7, 8]])
        C = A - B
        C_data = [[-4, -4], [-4, -4]]
        self.assertEqual(C._data, C_data)
        D = B - A
        D_data = [[4, 4], [4, 4]]
        self.assertEqual(D._data, D_data)

    def test_add_sub_errors(self):
        A = Matrix([[1, 2], [3, 4]])
        B = Matrix([[1, 2], [1, 2], [1, 2]])
        with self.assertRaises(ValueError):
            A + B

        with self.assertRaises(ValueError):
            A - B

        with self.assertRaises(TypeError):
            A + 1

        with self.assertRaises(TypeError):
            A - [[1, 2], [3, 4]]




