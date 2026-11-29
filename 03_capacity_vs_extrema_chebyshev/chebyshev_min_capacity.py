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

def chebyshev_value(k, x):
    # T_n with n = k+1 has exactly k interior extrema on [-1,1], all equal amplitude.
    n = k + 1
    x_unit = 2 * x - 1
    x_unit = min(1.0, max(-1.0, x_unit))
    y = math.cos(n * math.acos(x_unit))
    return (y + 1) / 2

def create_data(n_points, k):
    X = np.linspace(0, 1, n_points)
    Y = [chebyshev_value(k, xv) for xv in X]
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

def train_loss_for(k, hidden_size, n_points=100, num_epochs=2000, learning_rate=0.05, seed=42):
    random.seed(seed)
    X, Y = create_data(n_points, k)
    X_train, Y_train, X_test, Y_test = split_data(X, Y)
    w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o = initialize(hidden_size)
    for epoch in range(num_epochs):
        for x, y in zip(X_train, Y_train):
            hidden_output, network_output = forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)
            backward_pass([x], [y], hidden_output, network_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, learning_rate)
    train_loss = sum((y - forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)[1]) ** 2 for x, y in zip(X_train, Y_train)) / len(X_train)
    return train_loss

if __name__ == "__main__":
    K_LADDER = [1, 2, 3, 4, 5, 6]
    SEEDS = [1, 2, 3]
    THRESHOLD = 0.002
    H_MAX = 25

    results = []
    for k in K_LADDER:
        found_h = None
        last_avg = None
        for h in range(1, H_MAX + 1):
            losses = [train_loss_for(k, h, seed=s) for s in SEEDS]
            avg_loss = sum(losses) / len(losses)
            last_avg = avg_loss
            print(f"k={k} h={h:>2} avg_loss={avg_loss:.5f}", flush=True)
            if avg_loss < THRESHOLD:
                found_h = h
                break
        results.append({'k': k, 'h': found_h if found_h is not None else H_MAX,
                         'reached': found_h is not None, 'avg_loss': last_avg})
        status = f"reached at h={found_h}" if found_h else f"NOT reached by h={H_MAX} (last avg_loss={last_avg:.5f})"
        print(f"==> k={k}: {status}", flush=True)

    print("\nSummary:")
    for r in results:
        print(r)

    fig, ax = plt.subplots(figsize=(7, 5))
    ks = [r['k'] for r in results]
    hs = [r['h'] for r in results]
    colors = ['#1f6feb' if r['reached'] else '#d1242f' for r in results]
    ax.plot(ks, hs, color='#888888', linewidth=1, zorder=1)
    ax.scatter(ks, hs, c=colors, s=60, zorder=2)
    for r in results:
        marker = '' if r['reached'] else ' (not reached)'
        ax.annotate(f"h={r['h']}{marker}", (r['k'], r['h']), textcoords="offset points", xytext=(0, 8), fontsize=8, ha='center')
    ax.set_xlabel('number of interior extrema (k)')
    ax.set_ylabel(f'minimum hidden_size to reach avg train loss < {THRESHOLD}')
    ax.set_title('Minimum hidden-layer capacity vs. extrema count (Chebyshev family)')
    ax.set_xticks(ks)

    out_path = "chebyshev_min_capacity.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved plot to {out_path}")
