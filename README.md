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
│   ├── core.py
│   ├── operations.py
│   └── linalg.py
└── tests/
    ├── test_core.py
    ├── test_creation.py
    ├── test_operations.py
    └── test_properties.py
```

## 开发进度

- [x] **V1.0** 矩阵类设计与特殊矩阵创建
- [x] **V2.0** 矩阵基本运算与运算符重载
- [ ] **V3.0** 矩阵性质判断与高级线性代数运算（已完成九种性质判断，待完成高级线性代数运算）
- [ ] **V4.0** 异常处理与文件读写（TXT / CSV / JSON）
- [ ] **V5.0** 自动化单元测试（≥ 40 用例）与性能对比分析

## 环境要求

- Python 3.10+（核心功能仅依赖标准库）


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

### 3. 矩阵性质判断

支持以下 9 种矩阵性质判断（同时提供 `Matrix` 实例方法与 `matrix.linalg` 模块函数，均返回布尔值且不修改原矩阵）：

- `is_zero`、`is_identity`、`is_diagonal`、`is_upper_triangular`、`is_lower_triangular`
- `is_symmetric`、`is_skew_symmetric`、`is_orthogonal`、`is_invertible`

```python
import math
from matrix import Matrix

D = Matrix([[1, 2], [0, 3]])
print(D.is_upper_triangular())   # True
print(D.T.is_lower_triangular()) # True
print(D.is_invertible())         # True

# 45° 旋转矩阵：默认容限 tol=1e-9 下判定为正交矩阵
c, s = math.cos(math.pi / 4), math.sin(math.pi / 4)
R = Matrix([[c, -s], [s, c]])
print(R.is_orthogonal())         # True

# 精确比较 vs 容限比较
eps = Matrix([[1e-9]])
print(eps.is_zero())             # True（默认 tol=1e-9）
print(eps.is_zero(tol=0))        # False（容限为 0 时按精确值判断）
```

**约定与实现说明：**

- **非方阵约定**：仅 `is_zero` 支持任意形状的矩形矩阵；其余 8 项均限定为方阵性质，对非方阵调用时返回 `False`，不抛出形状异常。
- **精确相等与容限规则**：`==` 和 `!=` 始终保持精确比较；9 项性质判断均支持绝对误差容限 `tol`（默认 `1e-9`），两数满足 $|x - y| \le \text{tol}$ 即视为相等，`tol=0` 时退化为精确判断。`tol` 仅接受非负有限的整数或浮点数（负数、`inf`、`nan` 抛出 `ValueError`，布尔值及其他类型抛出 `TypeError`）。
- **可逆性判据（`is_invertible`）**：采用**带列部分主元的高斯消元法**（时间复杂度 $O(n^3)$，适用于任意正整数阶方阵）。依据“方阵可逆 $\iff$ 满秩 $\iff$ 化为上三角矩阵后每一列均存在非零主元”进行判断：每步在当前列及下方选取绝对值最大的元素所在行交换为主元行，既能处理左上角/主元位置为 0 的可逆矩阵（如置换矩阵），又能抑制浮点除法带来的舍入误差；若某列最大主元绝对值 $\le \text{tol}$，则判定矩阵奇异（不可逆），返回 `False`。

## 运行测试

```powershell
python -m unittest discover -s tests -v
```