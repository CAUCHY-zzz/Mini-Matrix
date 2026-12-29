# Mini Matrix

> A Matrix Computing Library from Scratch (Native Python)

一个使用原生 Python 从零实现的矩阵运算库，底层采用二维列表与面向对象设计，核心运算不依赖 NumPy、SciPy 等第三方库。

## 项目结构

```text
Mini-Matrix/
├── README.md
├── .gitignore
├── matrix/
│   ├── __init__.py
│   ├── operations.py
│   └── core.py
└── tests/
    ├── test_core.py
    ├── test_operations.py
    └── test_creation.py
```

## 开发进度

- [x] **V1.0** 矩阵类设计与特殊矩阵创建
- [x] **V2.0** 矩阵基本运算与运算符重载
- [ ] **V3.0** 矩阵性质判断与高级线性代数运算
- [ ] **V4.0** 异常处理与文件读写（TXT / CSV / JSON）
- [ ] **V5.0** 自动化单元测试（≥ 40 用例）与性能对比分析

## 环境要求

- Python 3.x（核心功能仅使用标准库）


## 快速上手

### 1. 创建矩阵与基础属性

```python
from matrix import Matrix, zeros, identity, diag

A = Matrix([[1, 2, 3], [4, 5, 6]])
print(A.shape)      # (2, 3)
print(A[1, 2])      # 6
print(A)

I = identity(3)
D = diag([2, -1.5, 0])
Z = zeros(2, 3)
```

### 2. 基本运算与 `*` / `@` 的区别

- `*` 用于**标量数乘**（`2 * A` / `A * 2`）或**同形矩阵对应元素相乘（Hadamard 积）**；
- `@` 用于**数学意义上的矩阵乘法**（要求左矩阵列数等于右矩阵行数）。

```python
from matrix import Matrix

A = Matrix([[1, 2], [3, 4]])
B = Matrix([[5, 6], [7, 8]])

print((A * B).to_list())    # 对应元素相乘：[[5, 12], [21, 32]]
print((A @ B).to_list())    # 矩阵乘法：    [[19, 22], [43, 50]]

print((2 * A).to_list())    # 数乘：        [[2, 4], [6, 8]]
print((A / 2).to_list())    # 数除：        [[0.5, 1.0], [1.5, 2.0]]
print(A.T.to_list())        # 转置：        [[1, 3], [2, 4]]
print((A ** 3).to_list())   # 矩阵快速幂：  [[37, 54], [81, 118]]

# 对于 2x3 的非方阵，* 可以逐元素相乘，而 @ 会因内侧维度不匹配报错
C = Matrix([[1, 2, 3], [4, 5, 6]])
print((C * C).to_list())      # [[1, 4, 9], [16, 25, 36]]
print((C @ C.T).to_list())    # [[14, 32], [32, 77]]
```

## 运行测试

```powershell
python -m unittest discover -s tests -v
```