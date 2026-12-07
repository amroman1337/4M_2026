# 4.1   var 12
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "lab4_1.json"


def rhs(x, state):
    y, z = state
    return [z, (2 * x * z - 2 * y) / (x * x + 1)]


def exact(x):
    return 1 + x - x * x


def add(a, b, factor=1.0):
    return [a[i] + factor * b[i] for i in range(len(a))]


def euler_step(x, state, h):
    return add(state, rhs(x, state), h)


def rk4_step(x, state, h):
    k1 = rhs(x, state)
    k2 = rhs(x + h / 2, add(state, k1, h / 2))
    k3 = rhs(x + h / 2, add(state, k2, h / 2))
    k4 = rhs(x + h, add(state, k3, h))
    return [state[i] + h * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6 for i in range(2)]


def solve(method, a, b, h):
    n = round((b - a) / h)
    if n < 1 or abs(a + n * h - b) > 1e-9:
        raise ValueError("Шаг должен делить интервал без остатка")
    xx = [a + i * h for i in range(n + 1)]
    states = [[1.0, 1.0]]
    if method == "Эйлер":
        for i in range(n):
            states.append(euler_step(xx[i], states[-1], h))
    elif method == "Рунге–Кутта 4":
        for i in range(n):
            states.append(rk4_step(xx[i], states[-1], h))
    elif method == "Адамс 4":
        for i in range(min(3, n)):
            states.append(rk4_step(xx[i], states[-1], h))
        for i in range(3, n):
            f0 = rhs(xx[i], states[i])
            f1 = rhs(xx[i - 1], states[i - 1])
            f2 = rhs(xx[i - 2], states[i - 2])
            f3 = rhs(xx[i - 3], states[i - 3])
            states.append(
                [
                    states[i][j] + h * (55 * f0[j] - 59 * f1[j] + 37 * f2[j] - 9 * f3[j]) / 24
                    for j in range(2)
                ]
            )
    else:
        raise ValueError("error")
    return xx, states


def print_table(method, xx, states, fine, p, precision):
    print(f"\n{method} (порядок p={p})")
    print(f'{"x":>7} {"y":>15} {"z=y\'":>15} {"точное y":>15} {"|ошибка|":>13} {"Р–Р оценка":>13}')
    worst = 0
    for i, (x, state) in enumerate(zip(xx, states)):
        err = abs(state[0] - exact(x))
        worst = max(worst, err)
        rr = abs(fine[2 * i][0] - state[0]) / (2**p - 1)
        print(
            f"{x:7.3f} {state[0]:15.{precision}f} {state[1]:15.{precision}f} {exact(x):15.{precision}f} {err:13.5e} {rr:13.5e}"
        )
    print(f"Максимальная абсолютная ошибка на сетке: {worst:.8e}")


def create_plot(results, a, b, h):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Графики пропущены: pip install matplotlib")
        return
    xx = [a + (b - a) * i / 400 for i in range(401)]
    fig, axes = plt.subplots(figsize=(9, 5))
    axes.plot(xx, [exact(x) for x in xx], color="black", lw=2.2, label="Точное решение")
    for name, (x, states) in results.items():
        axes.plot(x, [s[0] for s in states], marker="o", markersize=3, linestyle="--", label=name)
    axes.grid(alpha=0.3)
    axes.set(xlabel="x", ylabel="y", title=f"Задача 4.1, h={h}")
    axes.legend()
    fig.tight_layout()
    fig.savefig(BASE_DIR / "lab1_solutions.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(figsize=(9, 5))
    for name, (x, states) in results.items():
        axes.semilogy(
            x, [max(abs(s[0] - exact(t)), 1e-17) for t, s in zip(x, states)], marker=".", label=name
        )
    axes.grid(alpha=0.3)
    axes.set(xlabel="x", ylabel="Абсолютная ошибка", title="Задача 4.1: погрешности")
    axes.legend()
    fig.tight_layout()
    fig.savefig(BASE_DIR / "lab1_errors.png", dpi=170)
    plt.close(fig)


def main():
    with INPUT_FILE.open(encoding="utf-8") as f:
        cfg = json.load(f)
    a, b = cfg["interval"]
    h = float(cfg["h"])
    precision = int(cfg.get("precision", 8))
    print("Задача 4.1: (x^2 + 1)y″ − 2xy′ + 2y = 0   y(0)=1      y′(0)=1")
    print("Система: y′=z    z′=(2xz−2y)/(x^2 + 1)     точное y=1+x−x^2")
    print("Для Рунге–Ромберга дополнительно считаем на сетке h/2")
    results = {}
    for name, p in [("Эйлер", 1), ("Рунге–Кутта 4", 4), ("Адамс 4", 4)]:
        xx, states = solve(name, a, b, h)
        _, fine = solve(name, a, b, h / 2)
        results[name] = (xx, states)
        print_table(name, xx, states, fine, p, precision)
    create_plot(results, a, b, h)
    print("\nГрафики: lab1solutions.png, lab1_errors.png")


if __name__ == "__main__":
    main()
