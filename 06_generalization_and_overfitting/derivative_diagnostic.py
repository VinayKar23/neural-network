import random
import math
import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
from binary_search_capacity import initialize, sigmoid, forward_pass, backward_pass, split_data, SCHEDULE

def train_and_get_weights(target_fn, hidden_size, seed, total_epochs, base_lr, decay_every, decay_factor, n_points=100):
    random.seed(seed)
    X = np.linspace(0, 1, n_points)
    Y = [target_fn(xv) for xv in X]
    X_train, Y_train = split_data(X, Y)
    w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o = initialize(hidden_size)
    lr = base_lr
    for epoch in range(total_epochs):
        if epoch > 0 and epoch % decay_every == 0:
            lr *= decay_factor
        for x, y in zip(X_train, Y_train):
            hidden_output, network_output = forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)
            backward_pass([x], [y], hidden_output, network_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, lr)
    return w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o

def network_output(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o):
    _, out = forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)
    return out

CASES = [
    ("n=0.067 (hard)", lambda x: x ** (1/15), lambda x: (1/15) * x ** (1/15 - 1) if x > 1e-6 else float('nan')),
    ("n=0.5 (easy)", lambda x: x ** 0.5, lambda x: 0.5 * x ** (-0.5) if x > 1e-6 else float('nan')),
]
HIDDEN_SIZE = 20

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, (name, target_fn, true_deriv) in zip(axes, CASES):
    w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o = train_and_get_weights(target_fn, HIDDEN_SIZE, seed=1, **SCHEDULE)
    xs = np.linspace(0.002, 0.3, 150)  # zoom near x=0 where the action is
    net_vals = np.array([network_output(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o) for x in xs])
    net_deriv = np.gradient(net_vals, xs)
    true_d = np.array([true_deriv(x) for x in xs])

    ax.plot(xs, true_d, color='#444444', linewidth=2, linestyle='--', label='true derivative')
    ax.plot(xs, net_deriv, color='#1f6feb', linewidth=2, label="network's achieved derivative")
    ax.set_title(name)
    ax.set_xlabel('x (zoomed near 0)')
    ax.set_ylabel("dy/dx")
    ax.legend(frameon=True, facecolor='white', edgecolor='none', framealpha=0.9, fontsize=8)

plt.suptitle(f'Local derivative: network (hidden_size={HIDDEN_SIZE}) vs. true target, near x=0')
plt.tight_layout()
out_path = "derivative_diagnostic.png"
plt.savefig(out_path, dpi=150)
print(f"Saved plot to {out_path}")
