import random
import math
import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
from binary_search_capacity import initialize, forward_pass, backward_pass, SCHEDULE

def lyapunov_exponent(r, x0=0.2, n_discard=1000, n_accum=3000):
    x = x0
    for _ in range(n_discard):
        x = r * x * (1 - x)
    total = 0.0
    for _ in range(n_accum):
        deriv = max(abs(r * (1 - 2 * x)), 1e-12)
        total += np.log(deriv)
        x = r * x * (1 - x)
    return total / n_accum

def train_map(r, hidden_size, seed, total_epochs, base_lr, decay_every, decay_factor, n_points=100):
    random.seed(seed)
    X = np.linspace(0, 1, n_points)
    Y = [r * x * (1 - x) for x in X]
    indices = list(range(n_points))
    random.shuffle(indices)
    train_size = int(0.8 * n_points)
    train_idx = indices[:train_size]
    X_train = [X[i] for i in train_idx]
    Y_train = [Y[i] for i in train_idx]
    w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o = initialize(hidden_size)
    lr = base_lr
    for epoch in range(total_epochs):
        if epoch > 0 and epoch % decay_every == 0:
            lr *= decay_factor
        for x, y in zip(X_train, Y_train):
            hidden_output, network_output = forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)
            backward_pass([x], [y], hidden_output, network_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, lr)
    return w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o

def network_step(x, weights):
    w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o = weights
    _, out = forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)
    return out

def true_orbit(r, x0, n):
    xs = [x0]
    x = x0
    for _ in range(n - 1):
        x = r * x * (1 - x)
        xs.append(x)
    return np.array(xs)

def network_orbit(weights, x0, n):
    xs = [x0]
    x = x0
    for _ in range(n - 1):
        x = network_step(x, weights)
        xs.append(x)
    return np.array(xs)

HIDDEN_SIZE = 10
N = 60
CASES = [("r=3.2 (period-2)", 3.2), ("r=3.9 (chaotic)", 3.9)]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

for ax, (name, r) in zip(axes, CASES):
    weights = train_map(r, HIDDEN_SIZE, seed=1, **SCHEDULE)

    X_check = np.linspace(0, 1, 100)
    errs = [abs(network_step(x, weights) - r * x * (1 - x)) for x in X_check]
    eps_eff = max(np.mean(errs), 1e-10)
    print(f"{name}: mean single-step map fitting error = {eps_eff:.8f}", flush=True)

    true_traj = true_orbit(r, 0.2, N)
    net_traj = network_orbit(weights, 0.2, N)
    sep = np.abs(true_traj - net_traj)
    sep = np.maximum(sep, 1e-16)

    lam = lyapunov_exponent(r)
    nrange = np.arange(N)
    theoretical = eps_eff * np.exp(lam * nrange)

    ax.semilogy(nrange, sep, 'o-', color='#1f6feb', markersize=3, label="|true orbit - network's own orbit|")
    ax.semilogy(nrange, theoretical, '--', color='#d1242f', linewidth=1.5, label=f"predicted: ε·e^(λn), ε={eps_eff:.5f}, λ={lam:.3f}")
    ax.axhline(eps_eff, color='#888888', linestyle=':', linewidth=0.8, label=f'single-step map fitting error ε={eps_eff:.5f}')
    ax.set_title(name)
    ax.set_xlabel('iteration n (network running autoregressively)')
    ax.set_ylabel("deviation from true orbit (log scale)")
    ax.legend(fontsize=7)
    ax.set_ylim(1e-10, 2)

plt.suptitle("Network trained to fit the single-step map, then run autoregressively:\ndoes its tiny fitting error get amplified by the dynamics themselves?")
plt.tight_layout()
out_path = "autoregressive_divergence.png"
plt.savefig(out_path, dpi=150)
print(f"Saved plot to {out_path}")
