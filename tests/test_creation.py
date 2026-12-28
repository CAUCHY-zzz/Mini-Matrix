import unittest
from matrix import Matrix, zeros, ones, identity, diag, randint

class TestMatrixCreation(unittest.TestCase):

    def test_zeros_normal(self):
        A = zeros(2, 3)
        self.assertEqual(A.shape, (2, 3))
        self.assertEqual(A.size, 6)
        self.assertIsInstance(A, Matrix)
        for r in range(2):
            for c in range(3):
                self.assertEqual(A[r,c], 0)

    def test_ones_normal(self):
        A = ones(3, 1)
        self.assertEqual(A.shape, (3, 1))
        for r in range(3):
            for c in range(1):
                self.assertEqual(A[r, c], 1)

    def test_identity_normal(self):
        A = identity(3)
        for r in range(3):
            self.assertEqual(A[r, r], 1)
            for c in range(3):
                if r != c:
                    self.assertEqual(A[r,c], 0)
        
    def test_diag_normal(self):
        data = [2, -1.5, 0]
        A = diag(data)
        self.assertEqual(A.shape, (3, 3))
        for r in range(3):
            self.assertEqual(A[r, r], data[r])
            for c in range(3):
                if r != c:
                    self.assertEqual(A[r,c], 0)
    
    def test_randint_normal(self):
        A = randint(2, 4, -2, 3)
        self.assertEqual(A.shape, (2, 4))
        for r in range(2):
            for c in range(4):
                self.assertIsInstance(A[r, c], int)
                self.assertNotIsInstance(A[r,c], bool)
                self.assertTrue(-2 <= A[r, c] <= 3)

    def test_randint_equal_bounds(self):
        A = randint(2, 4, -3, -3)
        for r in range(2):
            for c in range(4):
                self.assertEqual(A[r, c], -3)
        
    def test_one_by_one(self):
        cases = [
            (zeros(1,1), 0),
            (ones(1,1), 1),
            (identity(1), 1),
            (diag([7]), 7),
            (randint(1, 1, 5, 5), 5)
        ]
        for m, expected in cases:
            self.assertIsInstance(m, Matrix)
            self.assertEqual(m.shape, (1, 1))
            self.assertTrue(m.is_square)
            self.assertTrue(m[0,0] == expected)
            M = m.copy()
            self.assertIsInstance(M, Matrix)

            M[0,0] = 888
            self.assertEqual(m[0,0], expected)

    def test_zeros_row_independence(self):
        M = zeros(2,3)
        M[0, 1] = 9
        for r in range(2):
            for c in range(3):
                if (r, c) != (0, 1):
                    self.assertEqual(M[r, c], 0)

    def test_identity_object_independence(self):
        A = identity(3)
        B = identity(3)
        A[0,0] = 999
        for r in range(3):
            for c in range(3):
                if r == c:
                    self.assertEqual(B[r, c], 1)
                else:
                    self.assertEqual(B[r, c], 0)
        self.assertIsNot(A, B)

    def test_diag_input_isolation(self):
        vals = [2, -1.5, 0]
        A = diag(vals)
        vals[0] = 999
        self.assertEqual(A[0,0], 2)
        A[1, 1] = 888
        self.assertEqual(vals[1], -1.5)

    def test_invalid_dimensions(self):
        for bad in [0, -1, -5]:
            with self.assertRaises(ValueError):
                zeros(bad, 2)
            with self.assertRaises(ValueError):
                zeros(2, bad)
            with self.assertRaises(ValueError):
                ones(bad, 2)
            with self.assertRaises(ValueError):
                ones(2, bad)
            with self.assertRaises(ValueError):
                identity(bad)
            with self.assertRaises(ValueError):
                randint(bad, 2, 2, 3)
            with self.assertRaises(ValueError):
                randint(2, bad, 2, 3)

        for bad in [2.3, True, "2"]:
            with self.assertRaises(TypeError):
                zeros(bad, 2)
            with self.assertRaises(TypeError):
                zeros(2, bad)
            with self.assertRaises(TypeError):
                ones(bad, 2)
            with self.assertRaises(TypeError):
                ones(2, bad)
            with self.assertRaises(TypeError):
                identity(bad)
            with self.assertRaises(TypeError):
                randint(bad, 2, 2, 3)
            with self.assertRaises(TypeError):
                randint(2, bad, 2, 3)

    def test_invalid_diag_and_randint_bounds(self):
        with self.assertRaises(ValueError):
            diag([])

        with self.assertRaises(ValueError):
           randint(2, 3, 3, 2)

        with self.assertRaises(TypeError):
            diag(1)

        with self.assertRaises(TypeError):
            diag([True, 2])

        with self.assertRaises(TypeError):
            diag(["x", 2])

        with self.assertRaises(TypeError):
            diag([[1,2], 2])

        with self.assertRaises(TypeError):
            randint(2, 1, True, 4)

        with self.assertRaises(TypeError):
            randint(2, 1, 2.5, 4)

        with self.assertRaises(TypeError):
            randint(2, 1, 2, False)

        with self.assertRaises(TypeError):
            randint(2, 1, 2, 4.5)

        

