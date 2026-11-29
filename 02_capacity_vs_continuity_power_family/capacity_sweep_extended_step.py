import random
import math
import numpy as np
import matplotlib.pyplot as plt

A, B, Y0 = 0.45, 0.55, 1.0

def extended_step(xv):
    if xv < A:
        return 0.0
    elif xv <= B:
        return ((xv - A) / (B - A)) * Y0
    else:
        return Y0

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

def create_data(n):
    X = np.linspace(0, 1, n)
    Y = [extended_step(xv) for xv in X]
    return X, Y

def split_data(X, Y):
    n = len(X)
    indices = list(range(n))
    random.shuffle(indices)
    train_size = int(0.8 * n)
    train_indices = indices[:train_size]
    test_indices = indices[train_size:]
    X_train = [X[i] for i in train_indices]
    Y_train = [Y[i] for i in train_indices]
    X_test = [X[i] for i in test_indices]
    Y_test = [Y[i] for i in test_indices]
    return X_train, Y_train, X_test, Y_test

def train_and_analyze(hidden_size, n=100, num_epochs=2000, learning_rate=0.05, seed=42):
    random.seed(seed)
    X, Y = create_data(n)
    X_train, Y_train, X_test, Y_test = split_data(X, Y)

    w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o = initialize(hidden_size)

    for epoch in range(num_epochs):
        for x, y in zip(X_train, Y_train):
            hidden_output, network_output = forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)
            backward_pass([x], [y], hidden_output, network_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, learning_rate)

    train_loss = sum((y - forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)[1]) ** 2 for x, y in zip(X_train, Y_train)) / len(X_train)

    neurons = []
    for j in range(hidden_size):
        w = w_i_to_h[j][0]
        b = b_i_to_h[j]
        wo = w_h_to_o[j]
        x0 = -b / w if abs(w) > 1e-9 else float('nan')
        neurons.append({'idx': j, 'x0': x0, 'w': w, 'wo': wo})

    x_dense = np.linspace(0, 1, 300)
    contributions = np.zeros((hidden_size, len(x_dense)))
    for j in range(hidden_size):
        w = w_i_to_h[j][0]
        b = b_i_to_h[j]
        wo = w_h_to_o[j]
        a = np.array(sigmoid([w * xv + b for xv in x_dense]))
        contributions[j] = wo * a

    total_output = contributions.sum(axis=0) + b_h_to_o[0]
    target = np.array([extended_step(xv) for xv in x_dense])

    slopes = np.gradient(contributions, x_dense, axis=1)
    dominant = np.argmax(np.abs(slopes), axis=0)
    switch_points = np.where(np.diff(dominant) != 0)[0]
    bounds = [0] + (switch_points + 1).tolist() + [len(dominant)]
    segments = [(x_dense[a], x_dense[b - 1], dominant[a]) for a, b in zip(bounds[:-1], bounds[1:])]

    return {
        'hidden_size': hidden_size, 'train_loss': train_loss, 'x_dense': x_dense,
        'target': target, 'total_output': total_output, 'neurons': neurons,
        'segments': segments,
    }

SIZES = [2, 5, 10, 20]
results = [train_and_analyze(h) for h in SIZES]

cmap = plt.get_cmap('viridis')
norm = plt.Normalize(vmin=0, vmax=1)

fig, axes = plt.subplots(
    2 * len(SIZES), 1, figsize=(9, 3.1 * len(SIZES)), sharex=True,
    gridspec_kw={'height_ratios': [2, 0.35] * len(SIZES)}
)

for i, res in enumerate(results):
    ax_out, ax_track = axes[2 * i], axes[2 * i + 1]
    x_dense = res['x_dense']

    ax_out.plot(x_dense, res['target'], color='#444444', linewidth=2, linestyle='--', label='target (extended-step)')
    ax_out.plot(x_dense, res['total_output'], color='#1f6feb', linewidth=2, label='network output')
    ax_out.set_title(f"hidden_size = {res['hidden_size']}   (train loss = {res['train_loss']:.4f})", fontsize=10, loc='left')
    if i == 0:
        ax_out.legend(frameon=True, facecolor='white', edgecolor='none', framealpha=0.9, loc='upper left', fontsize=8)

    for x_start, x_end, j in res['segments']:
        x0 = res['neurons'][j]['x0']
        color = cmap(norm(x0)) if not math.isnan(x0) and 0 <= x0 <= 1 else '#999999'
        ax_out.axvspan(x_start, x_end, color=color, alpha=0.18, linewidth=0)
        ax_track.axvspan(x_start, x_end, color=color, alpha=0.9, linewidth=0)
        if x_end - x_start > 0.03:
            ax_track.text((x_start + x_end) / 2, 0.5, str(j), ha='center', va='center', fontsize=7)

    ax_track.set_yticks([])
    ax_out.set_ylabel('y')

axes[-1].set_xlabel('x (domain)')
fig.suptitle('Effect of hidden-layer capacity on extended-step (ramp) approximation', y=0.995)

sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=axes.tolist())
cbar.set_label("owning neuron's threshold location x0")

out_path = "capacity_sweep_extended_step.png"
plt.savefig(out_path, dpi=150)
print(f"Saved plot to {out_path}")
for res in results:
    print(f"hidden_size={res['hidden_size']:>3}  train_loss={res['train_loss']:.5f}  num_ownership_segments={len(res['segments'])}")
