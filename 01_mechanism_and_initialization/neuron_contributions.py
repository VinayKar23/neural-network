import random
import math
import numpy as np
import matplotlib.pyplot as plt

random.seed(42)

def initialize(hidden_size, domain=(0.0, 1.0)):
    # Original neural.py initializes every neuron's bias at 0 and its weight
    # in +-0.1, which clusters every neuron's threshold x0 = -b/w near x=0
    # and keeps z = w*x+b inside sigmoid's near-linear band for the whole
    # domain -- the network never learns anything beyond the target's mean.
    # Here thresholds are spread evenly across the domain and weights are
    # steep enough that sigmoid actually saturates, so neurons start as
    # distinct, specialized step-detectors instead of near-identical linear units.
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

def backward_pass(X, Y, hidden_output, output_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, learning_rate=2.5e-5):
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
    Y = [0 if x < 0.5 else 1 for x in X]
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

n = 100
X, Y = create_data(n)
X_train, Y_train, X_test, Y_test = split_data(X, Y)

hidden_size = 50
w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o = initialize(hidden_size)

num_epochs = 2000
for epoch in range(num_epochs):
    for x, y in zip(X_train, Y_train):
        hidden_output, network_output = forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)
        backward_pass([x], [y], hidden_output, network_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, learning_rate=0.05)

train_loss = sum((y - forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)[1]) ** 2 for x, y in zip(X_train, Y_train)) / len(X_train)
print(f"Final train loss: {train_loss:.5f}")

# ---- Per-neuron interpretation: threshold location, steepness, output contribution ----
neurons = []
for j in range(hidden_size):
    w = w_i_to_h[j][0]
    b = b_i_to_h[j]
    wo = w_h_to_o[j]
    x0 = -b / w if abs(w) > 1e-9 else float('nan')
    neurons.append({'idx': j, 'x0': x0, 'w': w, 'wo': wo})

ranked = sorted(neurons, key=lambda t: -abs(t['wo']))
print(f"{'neuron':>6} {'threshold x0':>14} {'steepness w':>12} {'output weight':>14}")
for t in ranked[:15]:
    x0_str = f"{t['x0']:.3f}" if not math.isnan(t['x0']) else "n/a"
    print(f"{t['idx']:>6} {x0_str:>14} {t['w']:>12.3f} {t['wo']:>14.3f}")

# ---- Build each neuron's contribution curve across the domain ----
x_dense = np.linspace(0, 1, 300)
contributions = np.zeros((hidden_size, len(x_dense)))
for j in range(hidden_size):
    w = w_i_to_h[j][0]
    b = b_i_to_h[j]
    wo = w_h_to_o[j]
    a = np.array(sigmoid([w * xv + b for xv in x_dense]))
    contributions[j] = wo * a

total_output = contributions.sum(axis=0) + b_h_to_o[0]
target = np.array([0 if xv < 0.5 else 1 for xv in x_dense])

N_SHOW = 12
top_idx = [t['idx'] for t in ranked[:N_SHOW]]

cmap = plt.get_cmap('viridis')
norm = plt.Normalize(vmin=0, vmax=1)

# ---- Domain-ownership map: which neuron is most "active" (largest |slope|
# of its own contribution) at each point in the domain ----
slopes = np.gradient(contributions, x_dense, axis=1)
dominant = np.argmax(np.abs(slopes), axis=0)
switch_points = np.where(np.diff(dominant) != 0)[0]
segment_bounds = [0] + (switch_points + 1).tolist() + [len(dominant)]
segments = []
for a, b in zip(segment_bounds[:-1], segment_bounds[1:]):
    j = dominant[a]
    segments.append((x_dense[a], x_dense[b - 1], j))

print("\nDomain ownership (dominant neuron by local slope):")
for x_start, x_end, j in segments:
    print(f"  x in [{x_start:.3f}, {x_end:.3f}] -> neuron {j} (x0={neurons[j]['x0']:.3f})")

fig, (ax1, ax_track, ax2) = plt.subplots(
    3, 1, figsize=(9, 9.5), sharex=True,
    gridspec_kw={'height_ratios': [3, 0.5, 3]}
)

ax1.plot(x_dense, target, color='#444444', linewidth=2, linestyle='--', label='target (step)')
ax1.plot(x_dense, total_output, color='#1f6feb', linewidth=2, label='network output (sum over all neurons)')
ax1.set_ylabel('y')
ax1.set_title('Network output vs. target, with domain-ownership bands behind it')
ax1.legend(frameon=True, facecolor='white', edgecolor='none', framealpha=0.9, loc='upper left')

for x_start, x_end, j in segments:
    x0 = neurons[j]['x0']
    color = cmap(norm(x0)) if not math.isnan(x0) and 0 <= x0 <= 1 else '#999999'
    ax1.axvspan(x_start, x_end, color=color, alpha=0.18, linewidth=0)
    ax_track.axvspan(x_start, x_end, color=color, alpha=0.9, linewidth=0)
    if x_end - x_start > 0.04:
        ax_track.text((x_start + x_end) / 2, 0.5, str(j), ha='center', va='center', fontsize=7)

ax_track.set_yticks([])
ax_track.set_ylabel('owner', rotation=0, ha='right', va='center', fontsize=8)

for j in top_idx:
    x0 = neurons[j]['x0']
    color = cmap(norm(x0)) if not math.isnan(x0) and 0 <= x0 <= 1 else '#999999'
    ax2.plot(x_dense, contributions[j], linewidth=1.5, color=color)

ax2.axhline(0, color='#cccccc', linewidth=1)
ax2.set_xlabel('x (domain)')
ax2.set_ylabel("neuron's weighted contribution")
ax2.set_title(f"Top {N_SHOW} hidden neurons by |output weight|\n(color = neuron's threshold x0, viridis)")

sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=[ax1, ax_track, ax2])
cbar.set_label('threshold location x0')

out_path = "neuron_contributions.png"
plt.savefig(out_path, dpi=150)
print(f"\nSaved plot to {out_path}")
