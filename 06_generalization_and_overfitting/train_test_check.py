import random
import math
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
from binary_search_capacity import initialize, forward_pass, backward_pass, SCHEDULE

def chebyshev_value(k, x):
    n = k + 1
    x_unit = min(1.0, max(-1.0, 2 * x - 1))
    y = math.cos(n * math.acos(x_unit))
    return (y + 1) / 2

def train_test_loss(target_fn, hidden_size, seed, total_epochs, base_lr, decay_every, decay_factor, n_points=100):
    random.seed(seed)
    X = np.linspace(0, 1, n_points)
    Y = [target_fn(xv) for xv in X]
    indices = list(range(n_points))
    random.shuffle(indices)
    train_size = int(0.8 * n_points)
    train_idx = indices[:train_size]
    test_idx = indices[train_size:]
    X_train = [X[i] for i in train_idx]
    Y_train = [Y[i] for i in train_idx]
    X_test = [X[i] for i in test_idx]
    Y_test = [Y[i] for i in test_idx]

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

CASES = [
    ("n=1 (easy baseline)", (lambda x: x ** 1), 1),
    ("chebyshev k=1 (easy baseline)", (lambda x: chebyshev_value(1, x)), 2),
    ("n=0.125 (hard, reached)", (lambda x: x ** 0.125), 6),
    ("chebyshev k=4 (hard, reached)", (lambda x: chebyshev_value(4, x)), 6),
    ("chebyshev k=5 (hard, reached)", (lambda x: chebyshev_value(5, x)), 25),
]
SEEDS = [1, 2, 3, 4, 5]

for name, fn, h in CASES:
    trains, tests = [], []
    for s in SEEDS:
        tl, tel = train_test_loss(fn, h, s, **SCHEDULE)
        trains.append(tl)
        tests.append(tel)
    avg_train = sum(trains) / len(trains)
    avg_test = sum(tests) / len(tests)
    ratio = avg_test / avg_train if avg_train > 0 else float('inf')
    print(f"{name:<32} h={h:<3} avg_train={avg_train:.5f}  avg_test={avg_test:.5f}  test/train_ratio={ratio:.2f}")
