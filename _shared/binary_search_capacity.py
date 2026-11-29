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
    out = []
    for elem in x:
        if elem < -500:
            out.append(0.0)
        elif elem > 500:
            out.append(1.0)
        else:
            out.append(1 / (1 + math.exp(-elem)))
    return out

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
    X_test = [X[i] for i in test_indices]
    Y_test = [Y[i] for i in test_indices]
    return X_train, Y_train, X_test, Y_test

SCHEDULE = dict(total_epochs=6000, base_lr=0.08, decay_every=1500, decay_factor=0.5)

def train_with_schedule(target_fn, hidden_size, seed, total_epochs, base_lr, decay_every, decay_factor, n_points=100):
    random.seed(seed)
    X = np.linspace(0, 1, n_points)
    Y = [target_fn(xv) for xv in X]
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

def avg_loss_at(target_fn, hidden_size, seeds, schedule=SCHEDULE):
    results = [train_with_schedule(target_fn, hidden_size, seed=s, **schedule) for s in seeds]
    avg_train = sum(r[0] for r in results) / len(results)
    avg_test = sum(r[1] for r in results) / len(results)
    return avg_train, avg_test

def binary_search_min_capacity(target_fn, H_MIN=1, H_MAX=30, threshold=0.002, seeds=(1, 2, 3, 4, 5), schedule=SCHEDULE, log_prefix=""):
    cache = {}
    def achievable(h):
        if h not in cache:
            avg_train, avg_test = avg_loss_at(target_fn, h, seeds, schedule)
            cache[h] = (avg_train, avg_test)
            print(f"{log_prefix} h={h:>2} avg_train={avg_train:.5f} avg_test={avg_test:.5f}", flush=True)
        avg_train, avg_test = cache[h]
        return (avg_train, avg_test), (avg_train < threshold and avg_test < threshold)

    (train_max, test_max), ok_max = achievable(H_MAX)
    if not ok_max:
        return {'h': H_MAX, 'reached': False, 'avg_loss': train_max, 'avg_test': test_max, 'monotonicity_ok': None}

    (train_min, test_min), ok_min = achievable(H_MIN)
    if ok_min:
        found_h = H_MIN
    else:
        lo, hi = H_MIN, H_MAX
        while hi - lo > 1:
            mid = (lo + hi) // 2
            _, ok_mid = achievable(mid)
            if ok_mid:
                hi = mid
            else:
                lo = mid
        found_h = hi

    found_train, found_test = cache[found_h]
    monotonicity_ok = True
    if found_h - 1 >= H_MIN:
        _, ok_below = achievable(found_h - 1)
        if ok_below:
            monotonicity_ok = False
    if found_h + 1 <= H_MAX:
        _, ok_above = achievable(found_h + 1)
        if not ok_above:
            monotonicity_ok = False

    return {'h': found_h, 'reached': True, 'avg_loss': found_train, 'avg_test': found_test, 'monotonicity_ok': monotonicity_ok}
