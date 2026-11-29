import random
import math
import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
from binary_search_capacity import initialize, forward_pass, backward_pass, SCHEDULE

def split_data(X, Y):
    n = len(X)
    indices = list(range(n))
    random.shuffle(indices)
    train_size = int(0.8 * n)
    tr, te = indices[:train_size], indices[train_size:]
    return [X[i] for i in tr], [Y[i] for i in tr], [X[i] for i in te], [Y[i] for i in te]

def train_normalized(target_fn, hidden_size, seed, domain, y_scale_fn, total_epochs, base_lr, decay_every, decay_factor, n_points=100):
    random.seed(seed)
    lo, hi = domain
    X_raw = np.linspace(lo, hi, n_points)
    Y_raw = np.array([target_fn(x) for x in X_raw])
    X_norm = list((X_raw - lo) / (hi - lo))
    Y_norm = list(y_scale_fn(Y_raw))

    X_train, Y_train, X_test, Y_test = split_data(X_norm, Y_norm)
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

def binary_search_normalized(target_fn, domain, y_scale_fn, H_MIN=1, H_MAX=30, threshold=0.002, seeds=(1, 2, 3, 4, 5), schedule=SCHEDULE, log_prefix=""):
    cache = {}
    def achievable(h):
        if h not in cache:
            results = [train_normalized(target_fn, h, s, domain, y_scale_fn, **schedule) for s in seeds]
            avg_train = sum(r[0] for r in results) / len(results)
            avg_test = sum(r[1] for r in results) / len(results)
            cache[h] = (avg_train, avg_test)
            print(f"{log_prefix} h={h:>2} avg_train={avg_train:.5f} avg_test={avg_test:.5f}", flush=True)
        at, ate = cache[h]
        return (at, ate), (at < threshold and ate < threshold)

    (train_max, test_max), ok_max = achievable(H_MAX)
    if not ok_max:
        return {'h': H_MAX, 'reached': False, 'avg_loss': train_max, 'avg_test': test_max}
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
    ft, fte = cache[found_h]
    return {'h': found_h, 'reached': True, 'avg_loss': ft, 'avg_test': fte}

# ---- Width sweep, properly normalized: f(x)=x(W-x) on [0,W] -> normalized to canonical x(1-x) on [0,1] ----
WIDTHS = [1, 2, 5, 10, 20]
width_results = []
for W in WIDTHS:
    fn = (lambda x, W=W: x * (W - x))
    yscale = (lambda Y, W=W: Y / (W ** 2 / 4))
    r = binary_search_normalized(fn, (0, W), yscale, log_prefix=f"W={W}")
    r['W'] = W
    width_results.append(r)
    print(f"==> W={W}: h={r['h']} reached={r['reached']}", flush=True)

# ---- Height sweep, properly normalized: f(x)=A*x(1-x) on [0,1] -> normalized to canonical x(1-x) ----
AMPS = [1, 10, 100, 1000]
height_results = []
for A in AMPS:
    fn = (lambda x, A=A: A * x * (1 - x))
    yscale = (lambda Y, A=A: Y / (A / 4))
    r = binary_search_normalized(fn, (0, 1), yscale, log_prefix=f"A={A}")
    r['A'] = A
    height_results.append(r)
    print(f"==> A={A}: h={r['h']} reached={r['reached']}", flush=True)

print("\nWidth sweep (normalized) summary:")
for r in width_results:
    print(r)
print("\nHeight sweep (normalized) summary:")
for r in height_results:
    print(r)

# naive (non-normalized) results from the earlier run, for direct before/after comparison
naive_width = {1: 2, 2: 2, 5: 2, 10: 30, 20: 30}      # 30 = not reached
naive_width_reached = {1: True, 2: True, 5: True, 10: False, 20: False}
naive_height = {1: 2, 10: 2, 100: 2, 1000: 30}
naive_height_reached = {1: True, 10: True, 100: True, 1000: False}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

ws = [r['W'] for r in width_results]
norm_h = [r['h'] for r in width_results]
naive_h = [naive_width[w] for w in ws]
ax1.plot(ws, naive_h, 'o--', color='#d1242f', label='naive (no normalization)')
ax1.plot(ws, norm_h, 'o-', color='#1f6feb', label='properly normalized')
for w, h, r in zip(ws, norm_h, width_results):
    ax1.annotate(f"h={h}{'*' if not r['reached'] else ''}", (w, h), textcoords="offset points", xytext=(0, -14), fontsize=8, ha='center', color='#1f6feb')
ax1.set_xlabel('domain width W')
ax1.set_ylabel('minimum hidden_size')
ax1.set_title('Width sweep: naive vs. normalized')
ax1.legend(fontsize=8)

As_ = [r['A'] for r in height_results]
norm_h2 = [r['h'] for r in height_results]
naive_h2 = [naive_height[a] for a in As_]
ax2.plot(As_, naive_h2, 'o--', color='#d1242f', label='naive (no normalization)')
ax2.plot(As_, norm_h2, 'o-', color='#1f6feb', label='properly normalized')
for a, h, r in zip(As_, norm_h2, height_results):
    ax2.annotate(f"h={h}{'*' if not r['reached'] else ''}", (a, h), textcoords="offset points", xytext=(0, -14), fontsize=8, ha='center', color='#1f6feb')
ax2.set_xscale('log')
ax2.set_xlabel('amplitude A')
ax2.set_ylabel('minimum hidden_size')
ax2.set_title('Height sweep: naive vs. normalized')
ax2.legend(fontsize=8)

plt.suptitle('Resolving the scale-sweep confound: does capacity scale with raw size once properly normalized?')
plt.tight_layout()
out_path = "scale_sweep_normalized.png"
plt.savefig(out_path, dpi=150)
print(f"\nSaved plot to {out_path}")
