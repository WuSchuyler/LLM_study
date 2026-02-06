import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def bce_loss(y_hat: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    # y_hat, y: (N, 1)
    y_hat = np.clip(y_hat, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(y_hat) + (1.0 - y) * np.log(1.0 - y_hat)))


def demo_xor_backprop(seed: int = 0, hidden: int = 4, lr: float = 0.1, epochs: int = 5000) -> None:
    np.random.seed(seed)

    # XOR 数据
    X = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ],
        dtype=np.float64,
    )  # (4, 2)
    y = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float64)  # (4, 1)
    N = X.shape[0]

    # 2-layer MLP: 2 -> hidden -> 1
    # He 初始化/小随机初始化都可，这里用小随机
    W1 = 0.5 * np.random.randn(2, hidden)
    b1 = np.zeros((1, hidden))
    W2 = 0.5 * np.random.randn(hidden, 1)
    b2 = np.zeros((1, 1))

    for epoch in range(1, epochs + 1):
        # -------- forward --------
        z1 = X @ W1 + b1              # (N, hidden)
        a1 = np.tanh(z1)              # (N, hidden)
        z2 = a1 @ W2 + b2             # (N, 1)
        y_hat = sigmoid(z2)           # (N, 1)

        loss = bce_loss(y_hat, y)

        # -------- backward --------
        # BCE + sigmoid 的常用简化梯度：dz2 = (y_hat - y) / N
        dz2 = (y_hat - y) / N         # (N, 1)
        dW2 = a1.T @ dz2              # (hidden, 1)
        db2 = np.sum(dz2, axis=0, keepdims=True)  # (1, 1)

        da1 = dz2 @ W2.T              # (N, hidden)
        dz1 = da1 * (1.0 - np.tanh(z1) ** 2)      # tanh'(z)=1-tanh(z)^2
        dW1 = X.T @ dz1               # (2, hidden)
        db1 = np.sum(dz1, axis=0, keepdims=True)  # (1, hidden)

        # -------- SGD update --------
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

        if epoch % 500 == 0 or epoch == 1:
            print(f"epoch={epoch:4d} loss={loss:.6f}")

    # 训练后输出
    z1 = X @ W1 + b1
    a1 = np.tanh(z1)
    z2 = a1 @ W2 + b2
    y_hat = sigmoid(z2)

    print("\nXOR predictions (prob):")
    for xi, yi, pi in zip(X, y, y_hat):
        print(f"X={xi.astype(int)} y={int(yi[0])} p={pi[0]:.4f} pred={int(pi[0] >= 0.5)}")


if __name__ == "__main__":
    demo_xor_backprop()