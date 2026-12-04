import numpy as np


def parameter_counts(n, d, hidden_size=None):
    """Число параметров при D признаках, N токенах и скрытом слое ширины H."""
    size = n * d
    h = size if hidden_size is None else hidden_size
    return {
        "qkv": 3 * (d * d + d),
        "attention_entries": n * n,
        "attention_parameters": 0,
        "mlp": size * h + h + h * size + size,
    }


def softmax(z, axis=-1):
    """Применяет softmax вдоль выбранной оси."""
    z = np.asarray(z, dtype=float)
    exp = np.exp(z - np.max(z, axis=axis, keepdims=True))
    return exp / np.sum(exp, axis=axis, keepdims=True)


def self_attention(x, wq, wk, wv, bq, bk, bv):
    """Принимает X размера D×N, матрицы весов D×D и смещения длины D."""
    q = wq @ x + np.asarray(bq)[:, None]
    k = wk @ x + np.asarray(bk)[:, None]
    v = wv @ x + np.asarray(bv)[:, None]
    attention = softmax(q.T @ k / np.sqrt(q.shape[0]), axis=1)
    return v @ attention.T


def softmax_jacobian(z):
    """Возвращает матрицу J[i, j] = d softmax(z)[i] / d z[j]."""
    p = softmax(z)
    jacobian = -np.outer(p, p)
    for i, value in enumerate(p):
        # Суммируем остальные вероятности, чтобы не вычитать p[i] из 1.
        jacobian[i, i] = value * (p[:i].sum() + p[i + 1:].sum())
    return jacobian


if __name__ == "__main__":
    z = [-3, 1, 100, 5, -1]
    print("softmax:", softmax(z))
    print("Якобиан:")
    for row in softmax_jacobian(z):
        print("  ".join(f"{value:+.8e}" for value in row))
