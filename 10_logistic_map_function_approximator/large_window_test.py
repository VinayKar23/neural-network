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
HIDDEN_SIZES = [20, 50, 100, 150]
SCHEDULE_FAST = dict(total_epochs=1500, base_lr=0.08, decay_every=400, decay_factor=0.5)

for name, r in CASES:
    print(f"\n=== {name}, window n=3000..5000 (2000 points) ===")
    orbit = make_orbit(r)
    for h in HIDDEN_SIZES:
        tl, tel = train_eval(orbit, h, seed=1, **SCHEDULE_FAST)
        print(f"  hidden_size={h:>4}  train_loss={tl:.5f}  test_loss={tel:.5f}", flush=True)
