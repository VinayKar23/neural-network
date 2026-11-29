import random
import math
import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
from binary_search_capacity import initialize, forward_pass, backward_pass, split_data

def make_orbit(r, x0=0.2, n_total=150, n_discard=30):
    x = x0
    for _ in range(n_discard):
        x = r * x * (1 - x)
    orbit = []
    for _ in range(n_total - n_discard):
        x = r * x * (1 - x)
        orbit.append(x)
    return orbit

def train_eval(orbit, hidden_size, seed, total_epochs, base_lr, decay_every, decay_factor):
    n = len(orbit)
    X = list(np.linspace(0, 1, n))
    Y = orbit
    random.seed(seed)
    X_train, Y_train, X_test, Y_test = split_data(X, Y)
    w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o = initialize(hidden_size)
    lr = base_lr
    for epoch in range(total_epochs):
        if epoch > 0 and epoch % decay_every == 0:
            lr *= decay_factor
        for x, y in zip(X_train, Y_train):
            hidden_output, network_output = forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)
            if math.isnan(network_output):
                return float('inf'), float('inf'), None
            backward_pass([x], [y], hidden_output, network_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, lr)
    train_loss = sum((y - forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)[1]) ** 2 for x, y in zip(X_train, Y_train)) / len(X_train)
    test_loss = sum((y - forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)[1]) ** 2 for x, y in zip(X_test, Y_test)) / len(X_test)
    return train_loss, test_loss, (w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)

SCHEDULE_FIXED = dict(total_epochs=2000, base_lr=0.02, decay_every=500, decay_factor=0.5)
HIDDEN_SIZE = 100

R_SWEEP = np.arange(2.7, 3.3, 0.02)
print("Sweeping r across the first bifurcation (classical value r1=2.9967)...")
train_losses, test_losses = [], []
for r in R_SWEEP:
    orbit = make_orbit(r)
    tl, tel, _ = train_eval(orbit, HIDDEN_SIZE, seed=1, **SCHEDULE_FIXED)
    train_losses.append(tl)
    test_losses.append(tel)
    print(f"  r={r:.2f}  train={tl:.5f}  test={tel:.5f}", flush=True)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

ax1.plot(R_SWEEP, train_losses, 'o-', color='#1f6feb', label='train loss', markersize=4)
ax1.plot(R_SWEEP, test_losses, 'o-', color='#d1242f', label='test loss', markersize=4)
ax1.axvline(2.99671614, color='#238636', linestyle='--', linewidth=1.2, label='classical r1=2.9967')
ax1.set_xlabel('r')
ax1.set_ylabel('loss fitting orbit vs. index')
ax1.set_title(f'Does fitting difficulty jump at the first bifurcation?\n(hidden_size={HIDDEN_SIZE}, corrected lr=0.02)')
ax1.legend(fontsize=8)

# Curve-fit examples: just before, at, and after the bifurcation
example_rs = [2.9, 2.99, 3.1]
x_dense = np.linspace(0, 1, 120)
colors = ['#1f6feb', '#8250df', '#d1242f']
for r, c in zip(example_rs, colors):
    orbit = make_orbit(r)
    _, _, weights = train_eval(orbit, HIDDEN_SIZE, seed=1, **SCHEDULE_FIXED)
    if weights is None:
        continue
    w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o = weights
    net_out = [forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)[1] for x in x_dense]
    ax2.plot(np.linspace(0, 1, len(orbit)), orbit, 'o', color=c, markersize=3, alpha=0.5)
    ax2.plot(x_dense, net_out, '-', color=c, linewidth=1.5, label=f'r={r}')
ax2.set_xlabel('normalized index')
ax2.set_ylabel('x_n (dots) / network fit (lines)')
ax2.set_title('Curve fits just before/at/after r1')
ax2.legend(fontsize=8)

plt.tight_layout()
out_path = "bifurcation_via_fitting.png"
plt.savefig(out_path, dpi=150)
print(f"\nSaved plot to {out_path}")
