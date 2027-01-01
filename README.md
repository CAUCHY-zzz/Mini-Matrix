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
    ├── test_properties.py
    └── test_linalg.py
```

## 开发进度

- [x] **V1.0** 矩阵类设计与特殊矩阵创建
- [x] **V2.0** 矩阵基本运算与运算符重载
- [x] **V3.0** 矩阵性质判断与高级线性代数运算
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

### 4. 迹、Frobenius 范数、初等行变换、REF / RREF 与秩

同时提供 `Matrix` 实例方法与 `matrix.linalg` 模块函数，所有返回矩阵的操作均产生独立的新 `Matrix` 对象，不修改原矩阵：

- **标量度量**：`trace()`（仅方阵）、`frobenius_norm()`（任意形状）
- **三种初等行变换**（行号从 0 开始，越界抛 `IndexError`，非法类型抛 `TypeError`）：
  - `swap_rows(row1, row2)`：交换第 `row1` 行与第 `row2` 行
  - `multiply_row(row, scalar)`：将第 `row` 行乘以非零常数 `scalar`（`scalar == 0` 抛 `ValueError`）
  - `add_multiple_of_row(source_row, target_row, scalar)`：**参数顺序为 `(源行, 目标行, 倍数)`**，仅修改目标行（`target_row += scalar * source_row`），源行不变；两行相同时抛 `ValueError`
- **高斯消元与秩**（支持任意矩形矩阵，默认绝对容限 `tol=1e-9`）：
  - `ref(tol=1e-9)`：行阶梯形矩阵（零行在最下方、主元严格右移、主元下方为零）
  - `rref(tol=1e-9)`：最简行阶梯形矩阵（主元归一化为 1、主元列其余位置均为零）
  - `rank(tol=1e-9)`：返回整数秩（等于非零主元个数）

```python
from matrix import Matrix, diag

# 迹、Frobenius 范数与初等行变换
M = Matrix([[1, 2], [3, 4]])
print(M.trace())                             # 5
print(M.frobenius_norm())                    # sqrt(30) ≈ 5.4772
print(M.swap_rows(0, 1).to_list())           # [[3, 4], [1, 2]]
print(M.multiply_row(0, -0.5).to_list())     # [[-0.5, -1.0], [3, 4]]
print(M.add_multiple_of_row(0, 1, -3).to_list())  # 第 1 行加上第 0 行的 -3 倍：[[1, 2], [0, -2]]

# 矩形矩阵（3×4，第 0 列全零）的 REF、RREF 与秩
A = Matrix([
    [0, 2, 4, 2],
    [0, 1, 2, 1],
    [0, 0, 1, 3],
])
print(A.rref().to_list())  # [[0, 1, 0, -5], [0, 0, 1, 3], [0, 0, 0, 0]]
print(A.rank())            # 2

# 容限实验：数值秩 vs 精确秩
D = diag([1, 1e-9])
print(D.rank())            # 1（默认 tol=1e-9，|1e-9| <= tol 被视为零主元）
print(D.rank(tol=0))       # 2（tol=0 时按精确非零判断）
```

**容限实验与数值尺度说明：**

- 对角矩阵 `diag([1, 1e-9])` 在**数学上的精确秩为 2**，因为主对角线上两个元素 $1$ 和 $10^{-9}$ 都严格非零；而在默认容限 `tol=1e-9` 下，$|10^{-9}| \le 10^{-9}$ 落入零主元边界，因此数值秩降为 `1`，将 `tol=0` 时恢复严格判零得到 `2`。
- **`tol=0` 不能消除已发生的浮点舍入**：`tol=0` 仅表示对**消元计算结束后已经得到的数值**按 `x == 0` 严格判零，并不能消除之前二进制浮点除法和减法引入的舍入误差。
  - 以奇异矩阵 $P = \begin{pmatrix} 7 & 21 \\ 25 & 75 \end{pmatrix}$ 为例：选主元交换后消元倍数 $7 / 25 = 0.28$ 在 IEEE 754 二进制浮点下无法精确表示，算完第 1 行第 1 列后，**最后一个候选主元的残差为 `-3.552713678800501e-15`**；
  - 将矩阵放大 $10^6$ 倍得到 $10^6 P$ 后，**最后一个候选主元的残差同步放大为 `-3.552713678800501e-09`**（绝对值 $> 10^{-9}$）。
- **尺度感知主元容限与范数缩放**：
  - 高斯消元在 `tol > 0` 时采用尺度感知主元阈值 $\text{pivot\_tol} = \text{tol} \cdot \max(1, \text{scale})$（其中 $\text{scale}$ 为矩阵最大元素绝对值），既保证 $P$ 与 $10^6 P$ 均正确判为秩 1、不可逆、行列式为 0，又不破坏 `diag([1, 1e-9])` 与 `diag([1e-6, 1e-6])` 的判定；
  - `frobenius_norm` 先按矩阵最大元素绝对值 `scale` 归一化后再求平方和开方，防止 $10^{200}$ 平方上溢及 $10^{-200}$ 平方下溢。

### 5. 行列式、逆矩阵与求解线性方程组

同样提供 `Matrix` 实例方法与 `matrix.linalg` 模块函数，均支持容限参数 `tol=1e-9` 且绝不修改输入矩阵：

- **`det(tol=1e-9)`**：基于带列部分主元的高斯消元计算任意正整数阶方阵的行列式（考虑换行奇偶性变号，奇异方阵返回 `0`，非方阵抛 `ValueError`）。
- **`inverse(tol=1e-9)`**：通过增广矩阵 $[A \mid I]$ 的 RREF 求可逆方阵的逆矩阵 $A^{-1}$（非方阵或奇异矩阵抛 `ValueError`）。
- **`solve(b, tol=1e-9)`**（模块函数 `linalg.solve_linear_system(A, b, tol=1e-9)`）：求解任意 $m \times n$ 系数矩阵 $A$ 与 $m \times 1$ 列矩阵 $b$ 组成的线性方程组 $Ax = b$（支持方阵、超定与欠定方程组；类型错误抛 `TypeError`，维度不符或 `b` 非单列矩阵抛包含双方形状的 `ValueError`）。返回字典包含三类状态：
  - **唯一解**：`{"status": "unique", "solution": x}`（`x` 为 $n \times 1$ 列矩阵）
  - **无穷多解**：`{"status": "infinite", "particular_solution": x_p, "basis": [v_1, ...]}`（`x_p` 为特解，`basis` 为齐次方程 $Ax = 0$ 的基础解系，含 $n - \operatorname{rank}(A)$ 个线性无关的 $n \times 1$ 列矩阵）
  - **无解**：`{"status": "none"}`

```python
from matrix import Matrix

# 行列式与逆矩阵
A = Matrix([[1, 2, 3], [0, 1, 4], [5, 6, 0]])
print(A.det())                  # 1.0
print(A.inverse().to_list())    # [[-24, 18, 5], [20, -15, -4], [-5, 4, 1]]

# 1) 唯一解
res1 = A.solve(Matrix([[6], [10], [-7]]))
print(res1["status"])                    # "unique"
print(res1["solution"].to_list())        # [[1.0], [-2.0], [3.0]]

# 2) 无穷多解（3×4 欠定矩阵，第 0 列全零）
F = Matrix([[0, 2, 4, 2], [0, 1, 2, 1], [0, 0, 1, 3]])
res2 = F.solve(Matrix([[6], [3], [1]]))
print(res2["status"])                            # "infinite"
print(res2["particular_solution"].to_list())     # 特解 x_p
print([v.to_list() for v in res2["basis"]])      # 齐次基础解系（2 个线性无关基向量）

# 3) 无解
C = Matrix([[1, 0], [0, 1], [1, 1]])
res3 = C.solve(Matrix([[2], [-1], [2]]))
print(res3["status"])                            # "none"
```

**容限作用与数值限制说明：**

- `tol` 用于 `det`、`inverse`、`solve` 内部高斯消元的主元判零（结合尺度感知阈值 $\text{tol} \cdot \max(1, \text{scale})$），从而决定方阵是否奇异、增广矩阵的秩以及方程组是否相容；精确比较运算符 `==` / `!=` 保持不变。
- 本库基于 Python 双精度 IEEE 754 浮点数实现，对极端病态或近奇异矩阵（条件数接近 $1 / \text{tol}$ 及以上）可能存在显著舍入误差；此时应根据问题尺度合理调整 `tol`。

## 运行测试

```powershell
python -m unittest discover -s tests -v
```