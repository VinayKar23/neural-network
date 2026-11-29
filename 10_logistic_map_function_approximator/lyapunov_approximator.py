import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
from binary_search_capacity import binary_search_min_capacity, initialize, forward_pass, backward_pass, SCHEDULE
import random

R_LO, R_HI = 2.5, 4.0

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

def target_fn(x_norm):
    # x_norm in [0,1] maps to r in [R_LO, R_HI]
    r = R_LO + (R_HI - R_LO) * x_norm
    return lyapunov_exponent(r)

print("Precomputing target curve (for reference/plotting)...")
r_dense = np.linspace(R_LO, R_HI, 400)
lyap_dense = [lyapunov_exponent(r) for r in r_dense]

print("\nRunning capacity search on lambda(r) as a smooth regression target...")
result = binary_search_min_capacity(target_fn, log_prefix="lyap(r)")
print(f"\n==> Minimum hidden_size for lambda(r): h={result['h']} reached={result['reached']} "
      f"avg_train={result['avg_loss']:.5f} avg_test={result['avg_test']:.5f}")

# Train one network at a generous capacity to visually show the fit
def train_and_get_weights(hidden_size, seed, total_epochs, base_lr, decay_every, decay_factor, n_points=150):
    random.seed(seed)
    X = np.linspace(0, 1, n_points)
    Y = [target_fn(x) for x in X]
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

h_demo = max(result['h'], 20)
weights = train_and_get_weights(h_demo, seed=1, **SCHEDULE)
w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o = weights
x_norm_dense = (r_dense - R_LO) / (R_HI - R_LO)
net_out = [forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)[1] for x in x_norm_dense]

fig, ax = plt.subplots(figsize=(11, 6))
ax.plot(r_dense, lyap_dense, color='#444444', linewidth=1.5, label='true λ(r)')
ax.plot(r_dense, net_out, color='#1f6feb', linewidth=1.5, label=f'network fit (hidden_size={h_demo})')
ax.axhline(0, color='#888888', linewidth=0.8)
ax.axvline(3.83, color='#238636', linestyle='--', linewidth=1, label='period-3 window')
ax.set_xlabel('r')
ax.set_ylabel('λ(r)')
ax.set_title(f'Fitting the Lyapunov exponent as a smooth function of r\nminimum capacity to hit threshold: h={result["h"]} ({"reached" if result["reached"] else "not reached"})')
ax.legend(fontsize=9)
plt.tight_layout()
out_path = "lyapunov_approximator.png"
plt.savefig(out_path, dpi=150)
print(f"Saved plot to {out_path}")
