"""矩阵文件读写模块（支持 UTF-8 编码的 TXT / CSV / JSON 格式）。"""

import csv
import json
import math
import os

from .core import Matrix


def _validate_filepath(filepath):
    """校验文件路径类型并转为字符串路径（兼容 str 和 pathlib.Path）。"""
    if not isinstance(filepath, (str, os.PathLike)):
        raise TypeError("文件路径必须为字符串或路径对象")
    return os.fspath(filepath)


def _validate_matrix_for_save(matrix):
    """校验待保存对象为合法 Matrix 且所有元素均为有限数，返回数据副本。"""
    if not isinstance(matrix, Matrix):
        raise TypeError("待保存对象必须为 Matrix 实例")
    data = matrix.to_list()
    for r, row in enumerate(data, start=1):
        for c, val in enumerate(row, start=1):
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError(f"第 {r} 行第 {c} 列包含非有限浮点数 {val!r}，无法保存")
    return data


def _parse_number(token, filepath, row_num, col_num):
    """将文本单元解析为 int 或有限 float（保留大整数精度，不使用 eval）。"""
    text = token.strip()
    if text == "":
        raise ValueError(f"文件 '{filepath}' 第 {row_num} 行第 {col_num} 列存在空字段")
    if "_" in text:
        raise ValueError(
            f"文件 '{filepath}' 第 {row_num} 行第 {col_num} 列包含非法数字格式: {token!r}"
        )

    # 先尝试解析为整数，避免超大整数（如 9007199254740993）转 float 时丢失精度
    try:
        return int(text)
    except ValueError:
        pass

    try:
        value = float(text)
    except ValueError:
        raise ValueError(
            f"文件 '{filepath}' 第 {row_num} 行第 {col_num} 列不是合法数字: {token!r}"
        ) from None

    if not math.isfinite(value):
        raise ValueError(
            f"文件 '{filepath}' 第 {row_num} 行第 {col_num} 列不能为无穷大或 NaN: {token!r}"
        )
    return value


# ==========================================================
# TXT 读写
# ==========================================================

def save_txt(matrix, filepath):
    """将矩阵保存为 UTF-8 编码的 TXT 文件（每行一个矩阵行，数值间以空格分隔）。"""
    data = _validate_matrix_for_save(matrix)
    path = _validate_filepath(filepath)

    # 使用 with 上下文管理器，确保无论成功或异常都会关闭文件
    with open(path, "w", encoding="utf-8") as f:
        for row in data:
            f.write(" ".join(str(val) for val in row) + "\n")


def load_txt(filepath):
    """从 UTF-8 编码的 TXT 文件加载矩阵（兼容连续空格和制表符分隔）。"""
    path = _validate_filepath(filepath)
    data = []
    expected_cols = None

    # 文件不存在时，open 会原生抛出包含路径信息的 FileNotFoundError
    with open(path, "r", encoding="utf-8") as f:
        for row_num, raw_line in enumerate(f, start=1):
            # str.split() 无参调用会自动按任意连续空白（空格、制表符等）切分
            tokens = raw_line.split()
            if not tokens:
                raise ValueError(f"文件 '{path}' 第 {row_num} 行为空行，无法解析为矩阵")

            row = [
                _parse_number(token, path, row_num, col_num)
                for col_num, token in enumerate(tokens, start=1)
            ]

            if expected_cols is None:
                expected_cols = len(row)
            elif len(row) != expected_cols:
                raise ValueError(
                    f"文件 '{path}' 第 {row_num} 行列数（{len(row)}）与第 1 行（{expected_cols}）不一致"
                )
            data.append(row)

    if not data:
        raise ValueError(f"文件 '{path}' 为空文件，无法加载矩阵")

    return Matrix(data)


# ==========================================================
# CSV 读写（无表头，逗号分隔）
# ==========================================================

def save_csv(matrix, filepath):
    """将矩阵保存为 UTF-8 编码的 CSV 文件（每行一个矩阵行，逗号分隔，无表头）。"""
    data = _validate_matrix_for_save(matrix)
    path = _validate_filepath(filepath)

    # newline="" 是 Python csv 模块在 Windows 下的官方要求，防止行间出现多余空行
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(data)


def load_csv(filepath):
    """从 UTF-8 编码的 CSV 文件加载矩阵（无表头，拒绝空行与空字段）。"""
    path = _validate_filepath(filepath)
    data = []
    expected_cols = None

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        for row_num, raw_row in enumerate(reader, start=1):
            if not raw_row:
                raise ValueError(f"文件 '{path}' 第 {row_num} 行为空行，无法解析为矩阵")

            row = [
                _parse_number(cell, path, row_num, col_num)
                for col_num, cell in enumerate(raw_row, start=1)
            ]

            if expected_cols is None:
                expected_cols = len(row)
            elif len(row) != expected_cols:
                raise ValueError(
                    f"文件 '{path}' 第 {row_num} 行列数（{len(row)}）与第 1 行（{expected_cols}）不一致"
                )
            data.append(row)

    if not data:
        raise ValueError(f"文件 '{path}' 为空文件，无法加载矩阵")

    return Matrix(data)


# ==========================================================
# JSON 读写（二维数组）
# ==========================================================

def save_json(matrix, filepath):
    """将矩阵保存为 UTF-8 编码的 JSON 二维数组文件。"""
    data = _validate_matrix_for_save(matrix)
    path = _validate_filepath(filepath)

    # allow_nan=False 禁止写入非标准的 NaN / Infinity
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False)


def load_json(filepath):
    """从 UTF-8 编码的 JSON 二维数组文件加载矩阵。"""
    path = _validate_filepath(filepath)

    with open(path, "r", encoding="utf-8") as f:
        try:
            raw_data = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(f"文件 '{path}' 不是合法的 JSON 格式: {exc}") from None

    if not isinstance(raw_data, list):
        raise ValueError(f"文件 '{path}' 的 JSON 顶层必须是二维数组，不能是 {type(raw_data).__name__}")
    if len(raw_data) == 0:
        raise ValueError(f"文件 '{path}' 中的矩阵不能为空")

    data = []
    expected_cols = None
    for row_num, raw_row in enumerate(raw_data, start=1):
        if not isinstance(raw_row, list):
            raise ValueError(
                f"文件 '{path}' 第 {row_num} 行必须是数组（不接受一维数组或非列表元素）"
            )
        if len(raw_row) == 0:
            raise ValueError(f"文件 '{path}' 第 {row_num} 行为空数组，无法解析为矩阵")

        if expected_cols is None:
            expected_cols = len(raw_row)
        elif len(raw_row) != expected_cols:
            raise ValueError(
                f"文件 '{path}' 第 {row_num} 行列数（{len(raw_row)}）与第 1 行（{expected_cols}）不一致"
            )

        row = []
        for col_num, val in enumerate(raw_row, start=1):
            # Python 中 bool 是 int 的子类，必须先单独排除布尔值
            if isinstance(val, bool):
                raise ValueError(
                    f"文件 '{path}' 第 {row_num} 行第 {col_num} 列不能为布尔值: {val!r}"
                )
            if not isinstance(val, (int, float)):
                raise ValueError(
                    f"文件 '{path}' 第 {row_num} 行第 {col_num} 列不是合法数字: {val!r}"
                )
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError(
                    f"文件 '{path}' 第 {row_num} 行第 {col_num} 列不能为无穷大或 NaN: {val!r}"
                )
            row.append(val)
        data.append(row)

    return Matrix(data)


# ==========================================================
# 按扩展名自动分发的统一入口
# ==========================================================

def save_matrix(matrix, filepath):
    """根据文件扩展名（.txt / .csv / .json）自动选择格式保存矩阵。"""
    _validate_matrix_for_save(matrix)
    path = _validate_filepath(filepath)
    ext = os.path.splitext(path)[1].lower()

    match ext:
        case ".txt":
            save_txt(matrix, path)
        case ".csv":
            save_csv(matrix, path)
        case ".json":
            save_json(matrix, path)
        case _:
            raise ValueError(
                f"不支持的文件格式 '{ext}'（文件: '{path}'），仅支持 .txt、.csv、.json"
            )


def load_matrix(filepath):
    """根据文件扩展名（.txt / .csv / .json）自动选择格式加载矩阵。"""
    path = _validate_filepath(filepath)
    ext = os.path.splitext(path)[1].lower()

    match ext:
        case ".txt":
            return load_txt(path)
        case ".csv":
            return load_csv(path)
        case ".json":
            return load_json(path)
        case _:
            raise ValueError(
                f"不支持的文件格式 '{ext}'（文件: '{path}'），仅支持 .txt、.csv、.json"
            )

