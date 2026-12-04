import numpy as np


X = np.array([.03, .19, .34, .46, .78, .81, 1.08, 1.18, 1.39, 1.60, 1.65, 1.90])
Y = np.array([.67, .85, 1.05, 1.00, 1.40, 1.50, 1.30, 1.54, 1.55, 1.68, 1.73, 1.60])

MODELS = ("linear", "quadratic", "relu")
INITIAL = {
    "linear": [0., 0.],
    "quadratic": [0., 0., 0.],
    "relu": [.7, .4, .8, -.65, .8, -.4, .3],
}
WEIGHTS = {
    "linear": [0],
    "quadratic": [0, 1],
    "relu": [0, 2, 4, 5],
}
RATES = {"gd": .003, "sgd": .003, "nesterov": .001, "adam": .012}


def objective(z):
    """Функция из задачи 1."""
    return 1 - .5 * np.exp(-10 * (z - .65)**2) - .45 * np.exp(-50 * (z - .35)**2)


def golden_section(function, a, b, tol=1e-10):
    """Ищет минимум унимодальной функции на отрезке [a, b]."""
    if a >= b or tol <= 0:
        raise ValueError("Нужны a < b и положительная точность")
    ratio = (np.sqrt(5) - 1) / 2
    left = b - ratio * (b - a)
    right = a + ratio * (b - a)
    f_left, f_right = function(left), function(right)
    while b - a > tol and a < left < right < b:
        if f_left <= f_right:
            b, right, f_right = right, left, f_left
            left = b - ratio * (b - a)
            f_left = function(left)
        else:
            a, left, f_left = left, right, f_right
            right = a + ratio * (b - a)
            f_right = function(right)
    z = (a + b) / 2
    return z, function(z)


def predict(model, x, params):
    """Считает прогноз. Порядок параметров совпадает с формулами задания."""
    x = np.asarray(x)
    if model == "linear":
        w, b = params
        return w * x + b
    if model == "quadratic":
        w1, w2, b = params
        return w1 * x**2 + w2 * x + b
    if model == "relu":
        w11, b11, w12, b12, w21, w22, b21 = params
        h1 = np.maximum(0, w11 * x + b11)
        h2 = np.maximum(0, w12 * x + b12)
        return np.maximum(0, w21 * h1 + w22 * h2 + b21)
    raise ValueError(f"Неизвестная модель: {model}")


def loss(model, x, y, params, l2=0., scale=1.):
    """Сумма квадратов ошибок с масштабом для батча и штрафом на веса."""
    errors = y - predict(model, x, params)
    weights = np.asarray(params)[WEIGHTS[model]]
    return scale * np.sum(errors**2) + l2 * np.sum(weights**2)


def numerical_gradient(function, params, h=1e-5):
    """Считает градиент центральной разностью."""
    params = np.asarray(params, dtype=float)
    gradient = np.empty_like(params)
    for i in range(len(params)):
        plus = params.copy()
        minus = params.copy()
        plus[i] += h
        minus[i] -= h
        gradient[i] = (function(plus) - function(minus)) / (2 * h)
    return gradient


def train(model, x, y, method="gd", batch_size=None, epochs=400,
          learning_rate=None, l2=0., seed=42):
    """Возвращает параметры и потери на всей выборке до и после каждой эпохи."""
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 1 or x.shape != y.shape or len(x) == 0:
        raise ValueError("x и y должны быть одномерными массивами одной ненулевой длины")
    if method not in RATES:
        raise ValueError(f"Неизвестный метод: {method}")
    n = len(x)
    batch_size = n if batch_size is None or method == "gd" else batch_size
    if not 1 <= batch_size <= n:
        raise ValueError("Размер батча должен быть от 1 до размера выборки")
    rate = RATES[method] if learning_rate is None else learning_rate

    params = np.array(INITIAL[model])
    velocity = np.zeros_like(params)
    first = np.zeros_like(params)
    second = np.zeros_like(params)
    rng = np.random.default_rng(seed)
    history = [loss(model, x, y, params, l2)]
    step = 0

    for _ in range(epochs):
        order = np.arange(n) if method == "gd" else rng.permutation(n)
        for start in range(0, n, batch_size):
            indices = order[start:start + batch_size]
            xb, yb = x[indices], y[indices]
            scale = n / len(indices)

            def batch_loss(p):
                return loss(model, xb, yb, p, l2, scale)

            if method == "nesterov":
                gradient = numerical_gradient(batch_loss, params + .85 * velocity)
                velocity = .85 * velocity - rate * gradient
                params += velocity
            elif method == "adam":
                gradient = numerical_gradient(batch_loss, params)
                step += 1
                first = .9 * first + .1 * gradient
                second = .999 * second + .001 * gradient**2
                first_corrected = first / (1 - .9**step)
                second_corrected = second / (1 - .999**step)
                params -= rate * first_corrected / (np.sqrt(second_corrected) + 1e-8)
            else:
                params -= rate * numerical_gradient(batch_loss, params)

        history.append(loss(model, x, y, params, l2))

    return params, np.array(history)

