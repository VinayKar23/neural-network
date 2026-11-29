import numpy as np
import matplotlib.pyplot as plt

def orbit(r, x0, n):
    xs = [x0]
    x = x0
    for _ in range(n - 1):
        x = r * x * (1 - x)
        xs.append(x)
    return np.array(xs)

def lyapunov_exponent(r, x0=0.2, n_discard=1000, n_accum=5000):
    x = x0
    for _ in range(n_discard):
        x = r * x * (1 - x)
    total = 0.0
    for _ in range(n_accum):
        deriv = max(abs(r * (1 - 2 * x)), 1e-12)
        total += np.log(deriv)
        x = r * x * (1 - x)
    return total / n_accum

N = 60
EPS = 1e-5
CASES = [("r=3.2 (period-2, stable)", 3.2), ("r=3.9 (deep chaos)", 3.9)]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, (name, r) in zip(axes, CASES):
    x1 = orbit(r, 0.2, N)
    x2 = orbit(r, 0.2 + EPS, N)
    sep = np.abs(x1 - x2)
    sep = np.maximum(sep, 1e-16)  # avoid log(0)

    lam = lyapunov_exponent(r)
    n = np.arange(N)
    theoretical = EPS * np.exp(lam * n)

    ax.semilogy(n, sep, 'o-', color='#1f6feb', markersize=3, label='actual |x_n - x_n\'|')
    ax.semilogy(n, theoretical, '--', color='#d1242f', linewidth=1.5, label=f'predicted: ε·e^(λn), λ={lam:.3f}')
    ax.axhline(EPS, color='#888888', linewidth=0.8, linestyle=':', label=f'initial separation ε={EPS}')
    ax.set_title(name)
    ax.set_xlabel('iteration n')
    ax.set_ylabel("|x_n - x_n'|  (log scale)")
    ax.legend(fontsize=8)
    ax.set_ylim(1e-16, 2)

plt.suptitle("Sensitive dependence on initial conditions: two trajectories starting ε=1e-5 apart")
plt.tight_layout()
out_path = "sensitive_dependence.png"
plt.savefig(out_path, dpi=150)
print(f"Saved plot to {out_path}")
