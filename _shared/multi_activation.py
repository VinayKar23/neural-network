import random
import math
import numpy as np

def make_activation(kind):
    if kind == 'sigmoid':
        act = lambda zs: [1 / (1 + math.exp(-z)) for z in zs]
        deriv = lambda as_: [a * (1 - a) for a in as_]
    elif kind == 'tanh':
        act = lambda zs: [math.tanh(z) for z in zs]
        deriv = lambda as_: [1 - a * a for a in as_]
    elif kind == 'relu':
        act = lambda zs: [max(0.0, z) for z in zs]
        deriv = lambda as_: [1.0 if a > 0 else 0.0 for a in as_]
    else:
        raise ValueError(kind)
    return act, deriv

def initialize(hidden_size, domain=(0.0, 1.0), weight_range=(8, 15)):
    lo, hi = domain
    wlo, whi = weight_range
    w_i_to_h = []
    b_i_to_h = []
    for j in range(hidden_size):
        x0 = lo + (hi - lo) * (j + 0.5) / hidden_size
        w = random.choice([-1, 1]) * random.uniform(wlo, whi)
        b = -w * x0
        w_i_to_h.append([w])
        b_i_to_h.append(b)
    w_h_to_o = [random.uniform(-0.1, 0.1) for _ in range(hidden_size)]
    b_h_to_o = [0]
    return w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o

def forward_pass(X, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o, act):
    if isinstance(X, (int, float)):
        X = [X]
    hidden_layer_input = [sum(x * w for x, w in zip(X, weights)) + b for weights, b in zip(w_i_to_h, b_i_to_h)]
    hidden_layer_output = act(hidden_layer_input)
    output_layer_input = sum(h * w for h, w in zip(hidden_layer_output, w_h_to_o)) + b_h_to_o[0]
    return hidden_layer_output, output_layer_input

def backward_pass(X, Y, hidden_output, output_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, learning_rate, deriv):
    output_errors = [y - output_output for y in Y]
    output_gradients = [error * 1 for error in output_errors]
    for i in range(len(w_h_to_o)):
        w_h_to_o[i] += learning_rate * output_gradients[0] * hidden_output[i]
    b_h_to_o[0] += learning_rate * output_gradients[0]
    hidden_errors = [output_gradients[0] * w_h_to_o[i] for i in range(len(w_h_to_o))]
    hidden_gradients = [hidden_errors[i] * deriv([hidden_output[i]])[0] for i in range(len(hidden_output))]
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
    X_train = [X[i] for i in train_indices]
    Y_train = [Y[i] for i in train_indices]
    return X_train, Y_train

def train_with_schedule(target_fn, hidden_size, seed, activation, total_epochs, base_lr, decay_every, decay_factor, weight_range=(8, 15), n_points=100, domain=(0.0, 1.0)):
    act, deriv = make_activation(activation)
    random.seed(seed)
    lo, hi = domain
    X = np.linspace(lo, hi, n_points)
    Y = [target_fn(xv) for xv in X]
    X_train, Y_train = split_data(X, Y)
    w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o = initialize(hidden_size, domain=domain, weight_range=weight_range)
    lr = base_lr
    for epoch in range(total_epochs):
        if epoch > 0 and epoch % decay_every == 0:
            lr *= decay_factor
        for x, y in zip(X_train, Y_train):
            hidden_output, network_output = forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o, act)
            if math.isnan(network_output) or math.isinf(network_output):
                return float('inf')
            backward_pass([x], [y], hidden_output, network_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, lr, deriv)
    loss = sum((y - forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o, act)[1]) ** 2 for x, y in zip(X_train, Y_train)) / len(X_train)
    return loss
