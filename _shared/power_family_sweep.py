import random
import math
import numpy as np
import matplotlib.pyplot as plt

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

def create_data(n_points, exponent):
    X = np.linspace(0, 1, n_points)
    Y = [xv ** exponent for xv in X]
    return X, Y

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

def train_loss_for(exponent, hidden_size, n_points=100, num_epochs=2000, learning_rate=0.05, seed=42):
    random.seed(seed)
    X, Y = create_data(n_points, exponent)
    X_train, Y_train, X_test, Y_test = split_data(X, Y)
    w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o = initialize(hidden_size)
    for epoch in range(num_epochs):
        for x, y in zip(X_train, Y_train):
            hidden_output, network_output = forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)
            backward_pass([x], [y], hidden_output, network_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, learning_rate)
    train_loss = sum((y - forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)[1]) ** 2 for x, y in zip(X_train, Y_train)) / len(X_train)
    return train_loss

if __name__ == "__main__":
    import sys
    N_LADDER = [0, 1/15, 1/8, 1/5, 1/3, 1/2, 1, 2, 3, 5, 8, 15]
    HIDDEN_SIZES = [1, 2, 3, 5, 8, 12, 18, 25]

    print(f"{'n':>8} | " + " | ".join(f"h={h:>2}" for h in HIDDEN_SIZES))
    for n_exp in N_LADDER:
        losses = [train_loss_for(n_exp, h) for h in HIDDEN_SIZES]
        print(f"{n_exp:>8.3f} | " + " | ".join(f"{l:.4f}" for l in losses))
