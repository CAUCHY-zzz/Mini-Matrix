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
│   ├── linalg.py
│   ├── exceptions.py
│   └── file_io.py
└── tests/
    ├── test_core.py
    ├── test_creation.py
    ├── test_operations.py
    ├── test_properties.py
    ├── test_linalg.py
    ├── test_exceptions.py
    └── test_file_io.py
```

## 开发进度

- [x] **V1.0** 矩阵类设计与特殊矩阵创建
- [x] **V2.0** 矩阵基本运算与运算符重载
- [x] **V3.0** 矩阵性质判断与高级线性代数运算
- [x] **V4.0** 异常处理与文件读写（TXT / CSV / JSON）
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
- **精确相等、一般元素近似比较与消元判零规则的区别**：
  - `==` 和 `!=` 始终保持精确比较；
  - **一般元素比较**（`is_zero`～`is_orthogonal` 的逐元素判断，以及线性方程组消元后无主元行的右端矛盾检测）直接使用绝对误差容限：两数满足 $|x - y| \le \text{tol}$ 即视为相等，`tol=0` 时退化为精确相等 `x == y`；
  - **高斯消元主元判零**（`is_invertible`、`ref`、`rref`、`rank`、`det`、`inverse` 以及 `solve` 的系数列选主元）在 `tol > 0` 时使用尺度感知阈值 $\text{pivot\_tol} = \text{tol} \cdot \max(1, \text{scale})$，见下方说明。
  - `tol` 仅接受非负有限的整数或浮点数（负数、`inf`、`nan` 抛出 `ValueError`，布尔值及其他类型抛出 `TypeError`）。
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
  - 以奇异矩阵 $P = \begin{pmatrix} 7 & 21 \\ 25 & 75 \end{pmatrix}$ 为例：在 `tol=0` 下消元时，消元倍数 $7 / 25 = 0.28$ 在 IEEE 754 二进制浮点下无法精确表示，算完第 1 行第 1 列后，**最后一个候选主元的残差为 `-3.552713678800501e-15`**；
  - 将矩阵放大 $10^6$ 倍得到 $10^6 P$ 后，在 `tol=0` 下实测**最后一个候选主元的残差为 `-3.725290298461914e-09`**（量级约 $2.1\times 10^7$ 处的 1 ULP 为 $2^{-28}$，绝对值已大于默认容限 $10^{-9}$）。
- **尺度感知主元容限与范数缩放**：
  - 高斯消元在 `tol > 0` 时采用尺度感知主元阈值 $\text{pivot\_tol} = \text{tol} \cdot \max(1, \text{scale})$（其中 $\text{scale}$ 为参与选主元区域的最大元素绝对值），既保证 $P$ 与 $10^6 P$ 均正确判为秩 1、不可逆、行列式为 0，又不破坏 `diag([1, 1e-9])` 与 `diag([1e-6, 1e-6])` 的判定；
  - 在求解线性方程组 $Ax = b$ 时，**仅按系数矩阵 $A$ 计算 $\text{scale}$ 并仅在系数列选择变量主元**，右端列 $b$ 只跟随行变换、不参与选主元；消元后对左侧系数全零的行按一般容限 `tol` 检查右端是否非零，从而避免大常数右端（如 $b$ 含 $10^{10}$）错误抬高主元阈值而误杀系数列。
  - `frobenius_norm` 先按矩阵最大元素绝对值 `scale` 归一化后再求平方和开方，防止 $10^{200}$ 平方上溢及 $10^{-200}$ 平方下溢。

### 5. 行列式、逆矩阵与求解线性方程组

同样提供 `Matrix` 实例方法与 `matrix.linalg` 模块函数，均支持容限参数 `tol=1e-9` 且绝不修改输入矩阵：

- **`det(tol=1e-9)`**：基于带列部分主元的高斯消元计算任意正整数阶方阵的行列式（考虑换行奇偶性变号，奇异方阵返回 `0`，非方阵抛 `ShapeError`）。
- **`inverse(tol=1e-9)`**：通过增广矩阵 $[A \mid I]$ 的 RREF 求可逆方阵的逆矩阵 $A^{-1}$（非方阵抛 `ShapeError`，奇异方阵抛 `SingularMatrixError`）。
- **`solve(b, tol=1e-9)`**（模块函数 `linalg.solve_linear_system(A, b, tol=1e-9)`）：求解任意 $m \times n$ 系数矩阵 $A$ 与 $m \times 1$ 列矩阵 $b$ 组成的线性方程组 $Ax = b$（支持方阵、超定与欠定方程组；类型错误抛 `TypeError`，维度不符或 `b` 非单列矩阵抛包含双方形状的 `ShapeError`）。返回字典包含三类状态：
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

**容限作用、解集完整性与数值限制说明：**

- `tol` 在 `det`、`inverse` 中用于矩阵自身按 $\text{tol} \cdot \max(1, \text{scale})$ 的主元判零；在 `solve` 中，系数列主元判零按 $A$ 的尺度 $\text{tol} \cdot \max(1, \text{scale}_A)$ 判断，而无主元行的右端矛盾检测直接按绝对容限 `tol` 判断。精确比较运算符 `==` / `!=` 保持不变。
- **为什么只验证一个特解不足以说明无穷多解的解集完整（以样例 F 为例）**：对于 $3\times 4$ 系数矩阵 $F$（第 0 列全零、$\operatorname{rank}(F) = 2$），方程组 $Fx = b$ 的全部解构成一个**二维仿射子空间** $\{x_p + c_1 v_1 + c_2 v_2 \mid c_1, c_2 \in \mathbb{R}\}$。仅检验 $Fx_p \approx b$ 只能证明解集里**存在一个点**满足方程，无法发现基础解系遗漏维度（如漏掉全零列对应的自由变量）、基向量线性相关，或基向量并不满足齐次方程 $Fv_i \approx 0$ 等错误。完整验证需要同时核对特解满足 $Fx_p \approx b$、每个基向量满足 $Fv_i \approx 0$、基向量线性无关且个数等于 $n - \operatorname{rank}(F)$，以及将基向量的任意线性组合加到特解后仍满足原方程。
- 本库基于 Python 双精度 IEEE 754 浮点数实现，对极端病态或近奇异矩阵（条件数接近 $1 / \text{tol}$ 及以上）可能存在显著舍入误差；此时应根据问题尺度合理调整 `tol`。

### 6. 自定义异常体系

在 [matrix/exceptions.py](matrix/exceptions.py) 中定义了继承自 `ValueError` 的自定义异常体系（并在 `matrix` 包顶层导出），既允许调用方按具体异常类型分流处理，又完全兼容旧代码中的 `except ValueError`：

- **`MatrixError(ValueError)`**：矩阵库业务异常基类；
- **`ShapeError(MatrixError)`**：矩阵形状或维度不符合运算要求时抛出（如不同形状相加/相减/逐元素乘、内侧维度不匹配的矩阵乘法、非方阵求幂/迹/行列式/逆矩阵、线性方程组 $A$ 与 $b$ 维度不符），异常消息包含具体运算和实际矩阵形状；
- **`SingularMatrixError(MatrixError)`**：奇异方阵求逆时抛出（对同一奇异矩阵调用 `det()` 仍返回 `0`）。
- 通用 Python 异常继续保留原类型：越界访问抛 `IndexError`、除以零抛 `ZeroDivisionError`、类型错误抛 `TypeError`、读取不存在的文件抛 `FileNotFoundError`（含文件路径）。

```python
from matrix import Matrix, ShapeError, SingularMatrixError

for M in (Matrix([[1, 2], [2, 4]]), Matrix([[1, 2, 3], [4, 5, 6]])):
    try:
        inv = M.inverse()
    except SingularMatrixError as e:
        print("奇异矩阵不可逆：", e)
    except ShapeError as e:
        print("矩阵形状不合法：", e)
```

### 7. 矩阵文件读写（TXT / CSV / JSON）

在 [matrix/file_io.py](matrix/file_io.py) 中提供 UTF-8 编码的矩阵持久化功能，支持独立格式接口（`save_txt` / `load_txt`、`save_csv` / `load_csv`、`save_json` / `load_json`）、按扩展名自动分发的统一接口（`save_matrix` / `load_matrix`）以及 `Matrix.save(filepath)` / `Matrix.load(filepath)` 方法：

| 格式 | 扩展名 | 读写约定 |
|---|---|---|
| **TXT** | `.txt` | 每行表示矩阵的一行，写入时以空格分隔，读取时兼容连续空格与制表符 |
| **CSV** | `.csv` | 每行表示矩阵的一行，逗号分隔，无表头，拒绝空行与空字段（如 `1,,3`） |
| **JSON** | `.json` | 最外层为二维数组，每个内层数组表示一行，禁止 `NaN`/`Infinity` 与布尔值 |

- **精度与健壮性保障**：支持整数与有限浮点数（含负数与科学计数法）；TXT / CSV 解析时优先按 `int` 解析再回退 `float`，完整保留超大整数（如 `9007199254740993`）不发生浮点精度截断；全程使用 `with` 上下文管理器确保成功或报错后均关闭文件，不使用 `eval`；遇到空文件、空矩阵、空行数组（`[[]]`）、行长不一、一维 JSON 数组、非数字或布尔值时明确抛出含文件名与行列定位的 `ValueError`。

```python
from matrix import Matrix, save_matrix, load_matrix

A = Matrix([
    [-2, 0, 1.25],
    [9007199254740993, 0.004, 5],
])

# 方式一：通过 Matrix.save / Matrix.load（按扩展名自动选择格式）
A.save("sample.csv")
B = Matrix.load("sample.csv")
print(B == A, type(B[1, 0]))  # True <class 'int'>

# 方式二：通过模块函数读写 TXT / JSON
save_matrix(A, "sample.json")
C = load_matrix("sample.json")
print(C.shape)                # (2, 3)
```

## 运行测试

```powershell
python -m unittest discover -s tests -v
```