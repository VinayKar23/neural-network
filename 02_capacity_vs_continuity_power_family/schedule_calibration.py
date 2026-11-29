import random
import math
import numpy as np

def initialize(hidden_size, domain=(0.0, 1.0)):
    lo, hi = domain
    w_i_to_h = []
    b_i_to_h = []
    for j in range(hidden_size):
        x0 = lo + (hi - lo) * (j + 0.5) / hidden_size
        w = random.choice([-1, 1]) * random.uniform(8, 15)
        b = -w * x0
        w_i_to_h.append([w])
        b_i_to_h.append(b)
    w_h_to_o = [random.uniform(-0.1, 0.1) for _ in range(hidden_size)]
    b_h_to_o = [0]
    return w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o

def sigmoid(x):
    return [1 / (1 + math.exp(-elem)) for elem in x]

def sigmoid_derivative(x):
    return [elem * (1 - elem) for elem in x]

def forward_pass(X, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o):
    if isinstance(X, (int, float)):
        X = [X]
    hidden_layer_input = [sum(x * w for x, w in zip(X, weights)) + b for weights, b in zip(w_i_to_h, b_i_to_h)]
    hidden_layer_output = sigmoid(hidden_layer_input)
    output_layer_input = sum(h * w for h, w in zip(hidden_layer_output, w_h_to_o)) + b_h_to_o[0]
    return hidden_layer_output, output_layer_input

def backward_pass(X, Y, hidden_output, output_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, learning_rate):
    output_errors = [y - output_output for y in Y]
    output_gradients = [error * 1 for error in output_errors]
    for i in range(len(w_h_to_o)):
        w_h_to_o[i] += learning_rate * output_gradients[0] * hidden_output[i]
    b_h_to_o[0] += learning_rate * output_gradients[0]
    hidden_errors = [output_gradients[0] * w_h_to_o[i] for i in range(len(w_h_to_o))]
    hidden_gradients = [hidden_errors[i] * sigmoid_derivative([hidden_output[i]])[0] for i in range(len(hidden_output))]
    for i in range(len(w_i_to_h)):
        w_i_to_h[i][0] += learning_rate * hidden_gradients[i] * X[0]
    for j in range(len(b_i_to_h)):
        b_i_to_h[j] += learning_rate * hidden_gradients[j]

def split_data(X, Y):
    n_points = len(X)
    indices = list(range(n_points))
    random.shuffle(indices)
    train_size = int(0.8 * n_points)
    train_indices = indices[:train_size]
    test_indices = indices[train_size:]
    X_train = [X[i] for i in train_indices]
    Y_train = [Y[i] for i in train_indices]
    return X_train, Y_train

def chebyshev_value(k, x):
    n = k + 1
    x_unit = min(1.0, max(-1.0, 2 * x - 1))
    y = math.cos(n * math.acos(x_unit))
    return (y + 1) / 2

def train_with_schedule(target_fn, hidden_size, total_epochs, base_lr, decay_every, decay_factor, seed, n_points=100):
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
            if math.isnan(network_output):
                return float('nan')
            backward_pass([x], [y], hidden_output, network_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, lr)
    loss = sum((y - forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)[1]) ** 2 for x, y in zip(X_train, Y_train)) / len(X_train)
    return loss

CASES = [
    ("n=0.067 (power)", lambda x: x ** (1/15)),
    ("k=6 (chebyshev)", lambda x: chebyshev_value(6, x)),
]
SCHEDULES = [
    ("OLD: lr=0.05 fixed, 2000ep", dict(total_epochs=2000, base_lr=0.05, decay_every=999999, decay_factor=1.0)),
    ("A: lr=0.05->decay, 6000ep", dict(total_epochs=6000, base_lr=0.05, decay_every=1500, decay_factor=0.5)),
    ("B: lr=0.08->decay, 6000ep", dict(total_epochs=6000, base_lr=0.08, decay_every=1500, decay_factor=0.5)),
    ("C: lr=0.05->slow decay, 8000ep", dict(total_epochs=8000, base_lr=0.05, decay_every=2000, decay_factor=0.6)),
]
HIDDEN_SIZE = 20
SEEDS = [1, 2]

for case_name, fn in CASES:
    print(f"\n=== {case_name}  (hidden_size={HIDDEN_SIZE}) ===")
    for sched_name, params in SCHEDULES:
        losses = [train_with_schedule(fn, HIDDEN_SIZE, seed=s, **params) for s in SEEDS]
        avg = sum(losses) / len(losses)
        print(f"  {sched_name:<35} avg_loss={avg:.5f}  (runs: {[round(l,5) for l in losses]})")
