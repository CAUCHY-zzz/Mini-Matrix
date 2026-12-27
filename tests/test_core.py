import unittest
from matrix import Matrix

class TestDemo(unittest.TestCase):

    def test_basic_properties(self):
        A = Matrix([[1,2,3],[4,5,6]])

        self.assertEqual(A.rows, 2)
        self.assertEqual(A.cols, 3)
        self.assertEqual(A.shape, (2,3))
        self.assertEqual(A.size, 6)
        self.assertEqual(A.is_square, False)
        self.assertEqual(A[1,2], 6)

        B = Matrix([[1,2],[3,4]])

        self.assertEqual(B.is_square, True)

    def test_setitem_and_index_errors(self):
        A = Matrix([[1,2,3],[4,5,6]])

        A[0,1] = 99
        self.assertEqual(A[0,1], 99)

        with self.assertRaises(IndexError):
            A[-1,0]

        with self.assertRaises(IndexError):
            A[2,0]

        with self.assertRaises(TypeError):
            A[0]

        with self.assertRaises(TypeError):
            A[True,0]

        with self.assertRaises(TypeError):
            A[0,0] = "x"

        with self.assertRaises(TypeError):
            A[0,0] = True
        
    def test_input_isolation(self):
        raw = [[1,2],[3,4]]
        A = Matrix(raw)
        raw[0][0] = 999
        self.assertEqual(A[0,0], 1)

    def test_copy_independence(self):
        A = Matrix([[1,2,3],[4,5,6]])
        B = A.copy()
        self.assertIsInstance(B, Matrix)

        B[0,0] = 888
        self.assertEqual(A[0,0], 1)

    def test_invalid_matrix_inputs(self):
        with self.assertRaises(ValueError):
            Matrix([])

        with self.assertRaises(ValueError):
            Matrix([[1,2,3],[]])

        with self.assertRaises(ValueError):
            Matrix([[1,2,3],[1,2]])     

        with self.assertRaises(TypeError):
            Matrix([["x",1],[1,2]])

        with self.assertRaises(TypeError):
            Matrix([[True,1],[1,2]])

        with self.assertRaises(TypeError):
            Matrix([[None,1],[1,2]])

        with self.assertRaises(TypeError):
            Matrix([1,2,3])

    def test_str_format(self):
        A = Matrix([[1, 200], [45, 5]])
        expect = "[ 1  200 ]\n[ 45  5  ]"
        self.assertEqual(str(A), expect)
