import random
import math
import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
from binary_search_capacity import initialize, forward_pass, backward_pass, SCHEDULE

def train_and_eval_random(hidden_size, seed, total_epochs, base_lr, decay_every, decay_factor, n_points=100):
    random.seed(seed)
    X = np.linspace(0, 1, n_points)
    Y = [random.uniform(0, 1) for _ in range(n_points)]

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

HIDDEN_SIZES = [1, 2, 5, 10, 15, 20, 25, 30]
SEEDS = [1, 2, 3]

results = []
for h in HIDDEN_SIZES:
    train_losses, test_losses = [], []
    for s in SEEDS:
        tl, tel = train_and_eval_random(h, s, **SCHEDULE)
        train_losses.append(tl)
        test_losses.append(tel)
        print(f"h={h} seed={s} train_loss={tl:.5f} test_loss={tel:.5f}", flush=True)
    avg_train = sum(train_losses) / len(train_losses)
    avg_test = sum(test_losses) / len(test_losses)
    results.append({'h': h, 'avg_train': avg_train, 'avg_test': avg_test})
    print(f"==> h={h}: avg_train={avg_train:.5f} avg_test={avg_test:.5f}", flush=True)

print("\nTheoretical floor (Var of Uniform[0,1]) = 1/12 =", 1/12)

fig, ax = plt.subplots(figsize=(8, 5.5))
hs = [r['h'] for r in results]
trains = [r['avg_train'] for r in results]
tests = [r['avg_test'] for r in results]
ax.plot(hs, trains, 'o-', color='#1f6feb', label='train loss', linewidth=2, markersize=7)
ax.plot(hs, tests, 'o-', color='#d1242f', label='test loss', linewidth=2, markersize=7)
ax.axhline(1/12, color='#444444', linestyle=':', linewidth=1, label='naive mean-predictor floor (1/12)')
ax.set_xlabel('hidden_size')
ax.set_ylabel('MSE loss')
ax.set_title('Random (unlearnable) target: train vs. test loss as capacity grows')
ax.legend()
plt.tight_layout()
out_path = "random_function_test.png"
plt.savefig(out_path, dpi=150)
print(f"Saved plot to {out_path}")
