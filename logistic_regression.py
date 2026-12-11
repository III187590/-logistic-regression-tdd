# logistic_regression.py
"""Session-5 练习三：用梯度下降从零实现逻辑回归（TDD 红-绿-重构）。

对应 practice-pytest-TDD-3.md 中所有 `______YOUR_CODE_HERE_________` 空位的填写。
"""

import numpy as np


class MyOwnLogisticRegression:
    """二分类逻辑回归，损失函数为交叉熵（binary cross-entropy）。"""

    def __init__(self, learning_rate=0.001, n_iters=10000):
        self.lr = learning_rate      # 学习率
        self.n_iters = n_iters       # 迭代次数
        self.weights = None          # 权重向量，形状 (n_features,)
        self.bias = None             # 偏置（标量）

    def fit(self, X, y):
        """训练模型：X 形状 (n_samples, n_features)，y 取值为 0/1。"""
        n_samples, n_features = X.shape

        # Initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0

        # Gradient descent
        for _ in range(self.n_iters):
            # Linear combination —— z = X·w + b
            linear_model = np.dot(X, self.weights) + self.bias
            # Apply sigmoid —— p = σ(z)，把实数压到 (0,1) 当作“属于类 1 的概率”
            y_predicted = self._sigmoid(linear_model)

            # Compute gradients (log loss / binary cross-entropy derivatives)
            #   ∂L/∂w = (1/n)·Xᵀ(p - y)，∂L/∂b = (1/n)·Σ(p - y)
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)

            # Update parameters
            self.weights = self.weights - self.lr * dw
            self.bias = self.bias - self.lr * db

    def predict(self, X):
        """返回 0/1 类别标签（概率 > 0.5 判为类 1）。"""
        linear_model = np.dot(X, self.weights) + self.bias
        y_predicted = self._sigmoid(linear_model)
        # Convert probabilities to class labels (threshold = 0.5)
        y_predicted_cls = [1 if p > 0.5 else 0 for p in y_predicted]
        return np.array(y_predicted_cls)

    def score(self, X, y):
        """返回准确率（重构步骤中新增的便捷方法，测试仍然全绿）。"""
        predictions = self.predict(X)
        return np.mean(predictions == y)

    def _sigmoid(self, z):
        """σ(z) = 1 / (1 + e^{-z})"""
        return 1 / (1 + np.exp(-z))


if __name__ == "__main__":
    # 小演示：两个高斯簇，看模型能否把两类分开
    np.random.seed(42)
    n_samples = 200
    X_class0 = np.random.randn(n_samples // 2, 2) + [1, 1]
    X_class1 = np.random.randn(n_samples // 2, 2) + [4, 4]
    X = np.vstack([X_class0, X_class1])
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))

    model = MyOwnLogisticRegression(learning_rate=0.1, n_iters=2000)
    model.fit(X, y)
    print(f"weights = {model.weights}")
    print(f"bias    = {model.bias:.4f}")
    print(f"accuracy = {model.score(X, y):.4f}")
