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
                return float('inf'), float('inf')
            backward_pass([x], [y], hidden_output, network_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, lr)
    train_loss = sum((y - forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)[1]) ** 2 for x, y in zip(X_train, Y_train)) / len(X_train)
    test_loss = sum((y - forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)[1]) ** 2 for x, y in zip(X_test, Y_test)) / len(X_test)
    return train_loss, test_loss

SCHEDULE_FIXED = dict(total_epochs=2000, base_lr=0.02, decay_every=500, decay_factor=0.5)
HIDDEN_SIZE = 100

R_SWEEP = np.arange(3.35, 3.60, 0.01)
print("Sweeping r across the 2nd (r2=3.4482) and 3rd (r3=3.5436) bifurcations...")
train_losses, test_losses = [], []
for r in R_SWEEP:
    orbit = make_orbit(r)
    tl, tel = train_eval(orbit, HIDDEN_SIZE, seed=1, **SCHEDULE_FIXED)
    train_losses.append(tl)
    test_losses.append(tel)
    print(f"  r={r:.2f}  train={tl:.5f}  test={tel:.5f}", flush=True)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(R_SWEEP, train_losses, 'o-', color='#1f6feb', label='train loss', markersize=4)
ax.plot(R_SWEEP, test_losses, 'o-', color='#d1242f', label='test loss', markersize=4)
ax.axvline(3.44822717, color='#238636', linestyle='--', linewidth=1.2, label='classical r2=3.4482 (2->4)')
ax.axvline(3.54356051, color='#8250df', linestyle='--', linewidth=1.2, label='classical r3=3.5436 (4->8)')
ax.axvline(3.569946, color='#444444', linestyle=':', linewidth=1.2, label='chaos onset r_inf=3.5699')
ax.set_xlabel('r')
ax.set_ylabel('loss fitting orbit vs. index')
ax.set_title(f'Does fitting difficulty show distinct kinks at r2 and r3?\n(hidden_size={HIDDEN_SIZE}, corrected lr=0.02)')
ax.legend(fontsize=8)

plt.tight_layout()
out_path = "bifurcation_via_fitting_r2r3.png"
plt.savefig(out_path, dpi=150)
print(f"\nSaved plot to {out_path}")
