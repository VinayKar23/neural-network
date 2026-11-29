import random
import math
import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
from binary_search_capacity import initialize, forward_pass, backward_pass, split_data, SCHEDULE

def trapezoid_wave(p, steepness=3.0):
    def fn(x, p=p, steepness=steepness):
        i = round(x * 99)
        phase = i % p
        half = p / 2
        tri = (phase / half) if phase < half else (2 - phase / half)
        trap = (tri - 0.5) * steepness + 0.5
        return min(1.0, max(0.0, trap))
    return fn

def train_and_get_weights(target_fn, hidden_size, seed, total_epochs, base_lr, decay_every, decay_factor, n_points=100):
    random.seed(seed)
    X = np.linspace(0, 1, n_points)
    Y = [target_fn(x) for x in X]
    X_train, Y_train, X_test, Y_test = split_data(X, Y)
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
    return w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o

PERIODS = [2, 8, 32, 100]
HIDDEN_SIZE = 30

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()

for ax, p in zip(axes, PERIODS):
    fn = trapezoid_wave(p)
    x_dense = np.linspace(0, 1, 300)
    target = [fn(x) for x in x_dense]

    weights = train_and_get_weights(fn, HIDDEN_SIZE, seed=1, **SCHEDULE)
    ax.plot(x_dense, target, color='#444444', linewidth=1.5, linestyle='--', label='true trapezoid wave')
    if weights is not None:
        w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o = weights
        net_out = [forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)[1] for x in x_dense]
        ax.plot(x_dense, net_out, color='#1f6feb', linewidth=1.5, label='network output')
    else:
        ax.set_title(f"p={p}  [DIVERGED]", fontsize=10)
        ax.legend(fontsize=8)
        continue
    n_cycles = 100 / p
    ax.set_title(f"p={p}  (~{n_cycles:.1f} cycles across domain)", fontsize=10)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.legend(fontsize=8)

plt.suptitle(f'Trapezoid-wave fits at fixed hidden_size={HIDDEN_SIZE}, across periods (continuous, no discontinuity)')
plt.tight_layout()
out_path = "trapezoid_fit_visualization.png"
plt.savefig(out_path, dpi=150)
print(f"Saved plot to {out_path}")
