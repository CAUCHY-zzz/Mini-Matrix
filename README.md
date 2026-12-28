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
│   └── core.py
└── tests/
    ├── test_core.py
    └── test_creation.py
```

## 开发进度

- [x] **V1.0** 矩阵类设计与特殊矩阵创建
- [ ] **V2.0** 矩阵基本运算与运算符重载
- [ ] **V3.0** 矩阵性质判断与高级线性代数运算
- [ ] **V4.0** 异常处理与文件读写（TXT / CSV / JSON）
- [ ] **V5.0** 自动化单元测试（≥ 40 用例）与性能对比分析

## 环境要求

- Python 3.x（核心功能仅使用标准库）


## 快速上手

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

## 运行测试

```powershell
python -m unittest discover -s tests -v
```