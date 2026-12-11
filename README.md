# Logistic Regression from Scratch (TDD + PyTest)

对应练习：`practice-pytest-TDD-3.md`

## 目录结构

```
logistic_regression_tdd/
├── requirements.txt
├── logistic_regression.py      # 从零实现的逻辑回归（批量梯度下降）
├── tests/
│   └── test_logistic_regression.py
└── .github/workflows/test.yml
```

## 本地运行

```bash
pip install -r requirements.txt
pytest -v
```

预期：2 个测试全部 PASSED。

## 核心公式（梯度下降）

- 线性组合：`z = X·w + b`
- Sigmoid：`p = 1 / (1 + e^(−z))`
- 梯度（交叉熵）：`dw = (1/n)·Xᵀ(p − y)`，`db = (1/n)·Σ(p − y)`
- 预测：`p > 0.5 → 类 1，否则类 0`

## 关于测试数据的一处说明

讲义原文用的是 `[1,1]` 与 `[3,3]` 两个簇、`seed=42`。这两组数据重叠较多，
连最优线性分界面在该样本上也只有 0.925 准确率，无法通过 `assert accuracy > 0.95`。
因此测试里把第二类中心改为 `[4,4]` 拉开间距（代码结构、断言均与讲义保持一致），
其余未改动。

直接运行 `python logistic_regression.py` 可查看演示准确率。
