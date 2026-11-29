import random
import math
import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
from binary_search_capacity import initialize, forward_pass, backward_pass, SCHEDULE

def make_orbit(r, x0=0.2, n_total=150, n_discard=30):
    x = x0
    for _ in range(n_discard):
        x = r * x * (1 - x)
    orbit = []
    for _ in range(n_total - n_discard):
        x = r * x * (1 - x)
        orbit.append(x)
    return orbit

def train_on_orbit(orbit, hidden_size, seed, total_epochs, base_lr, decay_every, decay_factor):
    n = len(orbit)
    X = np.linspace(0, 1, n)
    Y = orbit
    random.seed(seed)
    indices = list(range(n))
    random.shuffle(indices)
    train_size = int(0.8 * n)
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
            if math.isnan(network_output):
                return None
            backward_pass([x], [y], hidden_output, network_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, lr)
    return (w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)

REGIMES = [
    ("r=0.7 (decay to 0)", 0.7),
    ("r=1.4 (fixed point)", 1.4),
    ("r=3.2 (period-2)", 3.2),
    ("r=3.5 (period-4)", 3.5),
    ("r=3.56 (period-8/16)", 3.56),
    ("r=3.7 (chaotic)", 3.7),
    ("r=3.83 (period-3 window)", 3.83),
    ("r=4.0 (fully chaotic)", 4.0),
]
HIDDEN_SIZE = 20

fig, axes = plt.subplots(4, 2, figsize=(13, 14))
axes = axes.flatten()

for ax, (name, r) in zip(axes, REGIMES):
    orbit = make_orbit(r)
    n = len(orbit)
    X = np.linspace(0, 1, n)
    weights = train_on_orbit(orbit, HIDDEN_SIZE, seed=1, **SCHEDULE)
    ax.plot(X, orbit, 'o', color='#444444', markersize=3, label='true orbit')
    if weights is not None:
        w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o = weights
        net_out = [forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)[1] for x in X]
        ax.plot(X, net_out, '-', color='#1f6feb', linewidth=1.5, label='network output')
    else:
        ax.set_title(name + " [DIVERGED]", fontsize=10)
        continue
    ax.set_title(name, fontsize=10)
    ax.set_xlabel('normalized iteration index')
    ax.set_ylabel('x_n')
    ax.legend(fontsize=7)

plt.suptitle(f'Logistic map orbit (post-transient) vs. trained network, hidden_size={HIDDEN_SIZE}', y=1.0)
plt.tight_layout()
out_path = "logistic_regime_plots.png"
plt.savefig(out_path, dpi=140)
print(f"Saved plot to {out_path}")
