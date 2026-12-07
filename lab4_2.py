# 4.2   var 12
import json
import math
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "lab4_2.json"


def exact(x):
    return 2 + x + 2 * x * math.log(abs(x))


def right_side(x, state):
    y, z = state
    return [z, (x * z - y) / (x * (x - 1))]


def rk4_step(x, state, h):
    def add(y, k, a):
        return [y[i] + a * k[i] for i in range(2)]

    k1 = right_side(x, state)
    k2 = right_side(x + h / 2, add(state, k1, h / 2))
    k3 = right_side(x + h / 2, add(state, k2, h / 2))
    k4 = right_side(x + h, add(state, k3, h))
    return [state[i] + h * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6 for i in range(2)]


def start_near_singular(a, h, curvature):
    # при x=1: y(1)=y'(1)=3, y''(1)=s
    t = h
    series_y = sum(((-1) ** k) * t ** (k + 2) / ((k + 1) * (k + 2)) for k in range(7))
    series_z = sum(((-1) ** k) * t ** (k + 1) / (k + 1) for k in range(8))
    return [3 + 3 * t + curvature * series_y, 3 + curvature * series_z]


def shoot_once(a, b, h, curvature):
    n = round((b - a) / h)
    xs = [a + i * h for i in range(n + 1)]
    states = [[3.0, 3.0], start_near_singular(a, h, curvature)]
    for i in range(1, n):
        states.append(rk4_step(xs[i], states[-1], h))
    yb, zb = states[-1]
    return xs, states, yb - 3 * zb + 4


def shooting(a, b, h, precision=1e-12):
    s0, s1 = 0.0, 3.0
    _, _, f0 = shoot_once(a, b, h, s0)
    steps = []
    for it in range(30):
        xs, states, f1 = shoot_once(a, b, h, s1)
        steps.append((it + 1, s1, f1))
        if abs(f1) < precision:
            return xs, states, s1, steps
        if abs(f1 - f0) < 1e-15:
            raise ArithmeticError("Не удалось выполнить метод секущих")
        s2 = s1 - f1 * (s1 - s0) / (f1 - f0)
        s0, s1, f0 = s1, s2, f1
    raise ArithmeticError("Метод стрельбы не достиг заданной точности")


def gaussian_elimination(A, b):
    n = len(b)
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(A[i][k]))
        if abs(A[pivot][k]) < 1e-14:
            raise ArithmeticError("Вырожденная система")
        A[k], A[pivot] = A[pivot], A[k]
        b[k], b[pivot] = b[pivot], b[k]
        for i in range(k + 1, n):
            if A[i][k] == 0:
                continue
            t = A[i][k] / A[k][k]
            A[i][k] = 0.0
            for j in range(k + 1, n):
                A[i][j] -= t * A[k][j]
            b[i] -= t * b[k]
    y = [0.0] * n
    for i in range(n - 1, -1, -1):
        y[i] = (b[i] - sum(A[i][j] * y[j] for j in range(i + 1, n))) / A[i][i]
    return y


def finite_difference(a, b, h):
    n = round((b - a) / h)
    if n < 3:
        raise ValueError("Нужно хотя бы три интервала")
    xs = [a + i * h for i in range(n + 1)]
    A = [[0.0] * (n + 1) for _ in range(n + 1)]
    rhs = [0.0] * (n + 1)
    A[0][0] = -3 / (2 * h)
    A[0][1] = 4 / (2 * h)
    A[0][2] = -1 / (2 * h)
    rhs[0] = 3.0
    # x(x-1)y'' -xy' +y=0; без деления на x(x-1)
    for i in range(1, n):
        x = xs[i]
        P = x * (x - 1)
        A[i][i - 1] = P / h**2 + x / (2 * h)
        A[i][i] = -2 * P / h**2 + 1
        A[i][i + 1] = P / h**2 - x / (2 * h)
    # y(3)-3y'(3)=-4 (односторонняя формула второго порядка)
    A[n][n] = 1 - 9 / (2 * h)
    A[n][n - 1] = 12 / (2 * h)
    A[n][n - 2] = -3 / (2 * h)
    rhs[n] = -4.0
    return xs, gaussian_elimination(A, rhs)


def print_table(title, xx, yy, fine, p, precision):
    print("\n" + title)
    print(f'{"x":>7} {"y числ.":>15} {"y точн.":>15} {"|ошибка|":>14} {"Р–Р оценка":>14}')
    errs = []
    for i, (x, y) in enumerate(zip(xx, yy)):
        err = abs(y - exact(x))
        errs.append(err)
        rr = abs(fine[2 * i] - y) / (2**p - 1)
        print(f"{x:7.3f} {y:15.{precision}f} {exact(x):15.{precision}f} {err:14.5e} {rr:14.5e}")
    print("Максимальная абсолютная ошибка:", f"{max(errs):.9e}")


def draw(a, b, results):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Для графиков установите matplotlib")
        return
    xx = [a + (b - a) * i / 500 for i in range(501)]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(xx, [exact(x) for x in xx], color="black", lw=2, label="Точное решение")
    for name, (x, y) in results.items():
        ax.plot(x, y, "--o", ms=3, label=name)
    ax.grid(alpha=0.3)
    ax.set(xlabel="x", ylabel="y", title="4.2 задача")
    ax.legend()
    fig.tight_layout()
    fig.savefig(BASE_DIR / "lab2_solutions.png", dpi=170)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, (x, y) in results.items():
        ax.semilogy(
            x, [max(abs(yi - exact(xi)), 1e-17) for xi, yi in zip(x, y)], label=name, marker="."
        )
    ax.grid(alpha=0.3)
    ax.set(xlabel="x", ylabel="|ошибка| (лог. шкала)", title="4.2 Ошибка методов")
    ax.legend()
    fig.tight_layout()
    fig.savefig(BASE_DIR / "lab2_errors.png", dpi=170)
    plt.close(fig)


def main():
    with INPUT_FILE.open(encoding="utf-8") as f:
        cfg = json.load(f)
    a, b = cfg["interval"]
    h = float(cfg["h"])
    p = int(cfg.get("precision", 8))
    for factor in (1, 2):
        n = round((b - a) / (h / factor))
        if abs(a + n * (h / factor) - b) > 1e-9:
            raise ValueError("Шаг должен делить интервал")
    if abs(a - 1) > 1e-10 or abs(b - 3) > 1e-10:
        raise ValueError("Данная программа для варианта 12 на [1,3]")
    print("x(x−1)y″−xy′+y=0; y′(1)=3; y(3)−3y′(3)=−4")
    print("Точное решение: 2+x+2x ln|x|")
    print("Особенность: x=1 вырожденная точка. Для гладкого решения y(1)=y′(1)=3")
    print("Стрельба: подбираем неизвестную кривизну s=y″(1), стартуем из x=1+h")
    xs, states, s, iterations = shooting(a, b, h)
    _, fine_states, _, _ = shooting(a, b, h / 2)
    shot = [v[0] for v in states]
    fine_shot = [v[0] for v in fine_states]
    print("\nСекущие для параметра s=y″(1):")
    for i, guess, resid in iterations:
        print(f"  шаг {i}: s={guess:.10f}, невязка={resid:.3e}")
    print("Найдено s=", f"{s:.10f}")
    print_table("Метод стрельбы + RK4 (p=4)", xs, shot, fine_shot, 4, p)
    xx, fd = finite_difference(a, b, h)
    _, fd_fine = finite_difference(a, b, h / 2)
    print_table("Конечно-разностный метод (p=2)", xx, fd, fd_fine, 2, p)
    draw(a, b, {"Стрельба": (xs, shot), "Конечные разности": (xx, fd)})
    print("\nГрафики: lab2_solutions.png, lab2_errors.png")


if __name__ == "__main__":
    main()
