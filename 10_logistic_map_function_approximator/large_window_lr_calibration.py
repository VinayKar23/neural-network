import random
import math
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
from binary_search_capacity import initialize, forward_pass, backward_pass, split_data

def make_orbit(r, x0=0.2, n_discard=3000, n_keep=2000):
    x = x0
    for _ in range(n_discard):
        x = r * x * (1 - x)
    orbit = []
    for _ in range(n_keep):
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

CASES = [("r=3.2 (period-2)", 3.2), ("r=3.9 (chaotic)", 3.9)]
HIDDEN_SIZE = 50
CANDIDATES = [
    ("lr=0.02, decay_every=500, 2000ep", dict(total_epochs=2000, base_lr=0.02, decay_every=500, decay_factor=0.5)),
    ("lr=0.01, decay_every=500, 2000ep", dict(total_epochs=2000, base_lr=0.01, decay_every=500, decay_factor=0.5)),
    ("lr=0.005, decay_every=500, 2000ep", dict(total_epochs=2000, base_lr=0.005, decay_every=500, decay_factor=0.5)),
    ("lr=0.002, decay_every=500, 2000ep", dict(total_epochs=2000, base_lr=0.002, decay_every=500, decay_factor=0.5)),
]

for name, r in CASES:
    print(f"\n=== {name}, hidden_size={HIDDEN_SIZE} ===")
    orbit = make_orbit(r)
    for cfg_name, params in CANDIDATES:
        tl, tel = train_eval(orbit, HIDDEN_SIZE, seed=1, **params)
        tl_s = f"{tl:.5f}" if tl != float('inf') else "DIVERGED"
        tel_s = f"{tel:.5f}" if tel != float('inf') else "DIVERGED"
        print(f"  {cfg_name:<35} train={tl_s}  test={tel_s}", flush=True)
