import os
from pathlib import Path
import tempfile
import unittest

from matrix import (
    Matrix,
    load_csv,
    load_json,
    load_matrix,
    load_txt,
    save_csv,
    save_json,
    save_matrix,
    save_txt,
)


class TestMatrixFileIO(unittest.TestCase):
    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        self.tmp_path = Path(self._tmp_dir.name)

    def _write_text(self, filename, content):
        path = self.tmp_path / filename
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(content)
        return path

    def test_manual_read_txt(self):
        cases = [
            ("spaces.txt", "-2  0  1.25\n3  4e-3  5\n"),
            ("tabs.txt", "-2\t\t0\t1.25\n3\t4e-3\t5\n"),
            ("mixed_no_trailing_newline.txt", "  -2\t 0   1.25 \n3  4e-3\t5"),
        ]
        for filename, content in cases:
            with self.subTest(filename=filename):
                path = self._write_text(filename, content)
                mat = load_txt(path)
                self.assertIsInstance(mat, Matrix)
                self.assertEqual(mat.shape, (2, 3))
                self.assertEqual(mat[1, 1], 0.004)
                self.assertEqual(mat.to_list(), [[-2, 0, 1.25], [3, 0.004, 5]])
                self.assertIs(type(mat[0, 0]), int)
                self.assertIs(type(mat[1, 2]), int)

    def test_manual_read_csv(self):
        path = self._write_text("manual.csv", "-2,0,1.25\n3,4e-3,5\n")
        for loader in (load_csv, load_matrix, Matrix.load):
            with self.subTest(loader=loader.__name__):
                mat = loader(path)
                self.assertIsInstance(mat, Matrix)
                self.assertEqual(mat.shape, (2, 3))
                self.assertEqual(mat[1, 1], 0.004)
                self.assertEqual(mat.to_list(), [[-2, 0, 1.25], [3, 0.004, 5]])
                self.assertIs(type(mat[0, 0]), int)

    def test_manual_read_json(self):
        path = self._write_text("manual.json", "[[-2,0,1.25],[3,4e-3,5]]")
        for loader in (load_json, load_matrix, Matrix.load):
            with self.subTest(loader=loader.__name__):
                mat = loader(path)
                self.assertIsInstance(mat, Matrix)
                self.assertEqual(mat.shape, (2, 3))
                self.assertEqual(mat[1, 1], 0.004)
                self.assertEqual(mat.to_list(), [[-2, 0, 1.25], [3, 0.004, 5]])
                self.assertIs(type(mat[0, 0]), int)

    def test_roundtrip_large_integer_all_formats(self):
        big_int = 9007199254740993  # 2**53 + 1，转 float 会丢失精度变成 9007199254740992.0
        original = Matrix([[-2, 0, 1.25], [big_int, 0.004, 5]])
        before = original.to_list()

        format_specs = [
            ("roundtrip.txt", save_txt, load_txt),
            ("roundtrip.csv", save_csv, load_csv),
            ("roundtrip.json", save_json, load_json),
            ("auto.TXT", save_matrix, load_matrix),
            ("auto.CSV", save_matrix, load_matrix),
            ("auto.JSON", save_matrix, load_matrix),
        ]
        for filename, saver, loader in format_specs:
            with self.subTest(filename=filename):
                path = self.tmp_path / filename
                saver(original, str(path))
                loaded = loader(path)
                self.assertEqual(loaded.shape, (2, 3))
                self.assertEqual(loaded, original)
                self.assertEqual(loaded[1, 0], big_int)
                self.assertIs(type(loaded[1, 0]), int)
                self.assertEqual(original.to_list(), before)

    def test_roundtrip_edge_shapes(self):
        matrices = [
            ("single_row", Matrix([[1, -2.5, 3]])),
            ("single_col", Matrix([[1], [2], [-3.5]])),
            ("one_by_one", Matrix([[-42]])),
        ]
        for label, mat in matrices:
            for ext in (".txt", ".csv", ".json"):
                with self.subTest(case=label, ext=ext):
                    path = self.tmp_path / f"{label}{ext}"
                    mat.save(path)
                    loaded = Matrix.load(path)
                    self.assertEqual(loaded.shape, mat.shape)
                    self.assertEqual(loaded, mat)

    def test_loaded_object_independence(self):
        original = Matrix([[1, 2, 3], [4, 5, 6]])
        for ext in (".txt", ".csv", ".json"):
            with self.subTest(ext=ext):
                path = self.tmp_path / f"indep{ext}"
                original.save(path)

                first = Matrix.load(path)
                second = Matrix.load(path)
                self.assertIsNot(first, original)
                self.assertIsNot(first, second)

                first[0, 0] = 999
                self.assertEqual(first[0, 0], 999)
                self.assertEqual(original.to_list(), [[1, 2, 3], [4, 5, 6]])
                self.assertEqual(second.to_list(), [[1, 2, 3], [4, 5, 6]])

                third = Matrix.load(path)
                self.assertEqual(third.to_list(), [[1, 2, 3], [4, 5, 6]])

    def test_invalid_txt_files(self):
        bad_cases = [
            ("empty.txt", "", None),
            ("whitespace_only.txt", "   \t  \n", "第 1 行"),
            ("blank_middle_line.txt", "1 2\n\n3 4\n", "第 2 行"),
            ("ragged.txt", "1 2 3\n4 5\n", "第 2 行"),
            ("non_number.txt", "1 2\n3 abc\n", "第 2 行第 2 列"),
            ("boolean_text.txt", "True 2\n3 4\n", "第 1 行第 1 列"),
            ("nan_text.txt", "1 nan\n3 4\n", "第 1 行第 2 列"),
            ("inf_text.txt", "1 -inf\n3 4\n", "第 1 行第 2 列"),
        ]
        for filename, content, location_hint in bad_cases:
            with self.subTest(filename=filename):
                path = self._write_text(filename, content)
                with self.assertRaises(ValueError) as ctx:
                    load_txt(path)
                msg = str(ctx.exception)
                self.assertIn(filename, msg)
                if location_hint is not None:
                    self.assertIn(location_hint, msg)
                # 失败后文件应已关闭，可以立即删除
                os.remove(path)

    def test_invalid_csv_files(self):
        bad_cases = [
            ("empty.csv", "", None),
            ("blank_line.csv", "1,2\n\n3,4\n", "第 2 行"),
            ("empty_field.csv", "1,,3\n4,5,6\n", "第 1 行第 2 列"),
            ("space_field.csv", "1, ,3\n4,5,6\n", "第 1 行第 2 列"),
            ("ragged.csv", "1,2,3\n4,5\n", "第 2 行"),
            ("non_number.csv", "1,2\n3,foo\n", "第 2 行第 2 列"),
            ("boolean.csv", "1,False\n3,4\n", "第 1 行第 2 列"),
            ("inf.csv", "1,inf\n3,4\n", "第 1 行第 2 列"),
        ]
        for filename, content, location_hint in bad_cases:
            with self.subTest(filename=filename):
                path = self._write_text(filename, content)
                with self.assertRaises(ValueError) as ctx:
                    load_csv(path)
                msg = str(ctx.exception)
                self.assertIn(filename, msg)
                if location_hint is not None:
                    self.assertIn(location_hint, msg)
                os.remove(path)

    def test_invalid_json_files(self):
        bad_cases = [
            ("empty.json", "", None),
            ("broken.json", "[[1, 2]", None),
            ("object_root.json", '{"a": 1}', None),
            ("empty_matrix.json", "[]", None),
            ("empty_row.json", "[[]]", "第 1 行"),
            ("one_dim.json", "[1, 2, 3]", "第 1 行"),
            ("ragged.json", "[[1, 2], [3]]", "第 2 行"),
            ("bool_val.json", "[[true, 2], [3, 4]]", "第 1 行第 1 列"),
            ("string_val.json", '[["1", 2], [3, 4]]', "第 1 行第 1 列"),
            ("null_val.json", "[[1, null], [3, 4]]", "第 1 行第 2 列"),
            ("nan_val.json", "[[1, NaN], [3, 4]]", "第 1 行第 2 列"),
            ("inf_val.json", "[[1, Infinity], [3, 4]]", "第 1 行第 2 列"),
        ]
        for filename, content, location_hint in bad_cases:
            with self.subTest(filename=filename):
                path = self._write_text(filename, content)
                with self.assertRaises(ValueError) as ctx:
                    load_json(path)
                msg = str(ctx.exception)
                self.assertIn(filename, msg)
                if location_hint is not None:
                    self.assertIn(location_hint, msg)
                os.remove(path)

    def test_file_not_found_and_invalid_arguments(self):
        # 读取不存在的文件：保留 FileNotFoundError 且错误信息中包含路径
        missing_cases = [
            ("missing_a.txt", load_txt),
            ("missing_b.csv", load_csv),
            ("missing_c.json", load_json),
            ("missing_d.txt", load_matrix),
            ("missing_e.json", Matrix.load),
        ]
        for filename, loader in missing_cases:
            with self.subTest(filename=filename, loader=loader.__name__):
                missing_path = self.tmp_path / filename
                with self.assertRaises(FileNotFoundError) as ctx:
                    loader(missing_path)
                self.assertIn(filename, str(ctx.exception))

        # 不支持的扩展名
        A = Matrix([[1, 2], [3, 4]])
        with self.assertRaises(ValueError):
            save_matrix(A, self.tmp_path / "matrix.yaml")
        with self.assertRaises(ValueError):
            load_matrix(self.tmp_path / "matrix.yaml")

        # 参数类型错误
        with self.assertRaises(TypeError):
            save_txt([[1, 2]], self.tmp_path / "bad.txt")
        with self.assertRaises(TypeError):
            save_matrix(A, 12345)
        with self.assertRaises(TypeError):
            load_matrix(12345)

        # 包含非有限浮点数的矩阵拒绝保存
        for bad_mat in (Matrix([[float("inf")]]), Matrix([[float("nan")]])):
            with self.assertRaises(ValueError):
                save_json(bad_mat, self.tmp_path / "nonfinite.json")


if __name__ == "__main__":
    unittest.main()
