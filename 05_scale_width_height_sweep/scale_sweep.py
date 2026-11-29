import math
import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
from binary_search_capacity import initialize, split_data, forward_pass, backward_pass, SCHEDULE
import random

def train_with_schedule_domain(target_fn, hidden_size, seed, domain, total_epochs, base_lr, decay_every, decay_factor, n_points=100):
    random.seed(seed)
    lo, hi = domain
    X = np.linspace(lo, hi, n_points)
    Y = [target_fn(xv) for xv in X]
    X_train, Y_train = split_data(X, Y)
    w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o = initialize(hidden_size, domain=domain)
    lr = base_lr
    for epoch in range(total_epochs):
        if epoch > 0 and epoch % decay_every == 0:
            lr *= decay_factor
        for x, y in zip(X_train, Y_train):
            hidden_output, network_output = forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)
            if math.isnan(network_output):
                return float('inf')
            backward_pass([x], [y], hidden_output, network_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, lr)
    loss = sum((y - forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)[1]) ** 2 for x, y in zip(X_train, Y_train)) / len(X_train)
    return loss

def relative_threshold(target_fn, domain, base_threshold=0.002, n_points=100, baseline_variance=None):
    lo, hi = domain
    X = np.linspace(lo, hi, n_points)
    Y = np.array([target_fn(x) for x in X])
    variance = Y.var()
    if baseline_variance is None:
        return base_threshold, variance
    return base_threshold * (variance / baseline_variance), variance

def binary_search_min_capacity_domain(target_fn, domain, H_MIN=1, H_MAX=30, threshold=0.002, seeds=(1, 2, 3, 4, 5), schedule=SCHEDULE, log_prefix=""):
    cache = {}
    def achievable(h):
        if h not in cache:
            losses = [train_with_schedule_domain(target_fn, h, s, domain, **schedule) for s in seeds]
            avg = sum(losses) / len(losses)
            cache[h] = avg
            print(f"{log_prefix} h={h:>2} avg_loss={avg:.5f}", flush=True)
        return cache[h], cache[h] < threshold

    avg_max, ok_max = achievable(H_MAX)
    if not ok_max:
        return {'h': H_MAX, 'reached': False, 'avg_loss': avg_max}
    avg_min, ok_min = achievable(H_MIN)
    if ok_min:
        found_h = H_MIN
    else:
        lo, hi = H_MIN, H_MAX
        while hi - lo > 1:
            mid = (lo + hi) // 2
            avg_mid, ok_mid = achievable(mid)
            if ok_mid:
                hi = mid
            else:
                lo = mid
        found_h = hi
    return {'h': found_h, 'reached': True, 'avg_loss': cache[found_h]}

# Baseline: f(x) = x*(1-x) on [0,1] -- this is both W=1 and A=1, defines the reference variance
_, BASE_VAR = relative_threshold(lambda x: x * (1 - x), (0, 1))
print(f"Baseline variance (W=1 / A=1 reference): {BASE_VAR:.6f}")

# ---- Width sweep: f(x) = x*(W-x) on domain [0, W] ----
WIDTHS = [1, 2, 5, 10, 20]
width_results = []
for W in WIDTHS:
    fn = (lambda x, W=W: x * (W - x))
    thr, var = relative_threshold(fn, (0, W), baseline_variance=BASE_VAR)
    print(f"W={W}: variance={var:.4f} relative_threshold={thr:.6f}")
    r = binary_search_min_capacity_domain(fn, domain=(0, W), threshold=thr, log_prefix=f"W={W}")
    r['W'] = W
    width_results.append(r)
    print(f"==> W={W}: h={r['h']} reached={r['reached']}", flush=True)

# ---- Height sweep: f(x) = A*x*(1-x) on domain [0,1] ----
AMPS = [1, 10, 100, 1000]
height_results = []
for A in AMPS:
    fn = (lambda x, A=A: A * x * (1 - x))
    thr, var = relative_threshold(fn, (0, 1), baseline_variance=BASE_VAR)
    print(f"A={A}: variance={var:.4f} relative_threshold={thr:.6f}")
    r = binary_search_min_capacity_domain(fn, domain=(0, 1), threshold=thr, log_prefix=f"A={A}")
    r['A'] = A
    height_results.append(r)
    print(f"==> A={A}: h={r['h']} reached={r['reached']}", flush=True)

print("\nWidth sweep summary:")
for r in width_results:
    print(r)
print("\nHeight sweep summary:")
for r in height_results:
    print(r)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ws = [r['W'] for r in width_results]
whs = [r['h'] for r in width_results]
ax1.plot(ws, whs, 'o-', color='#1f6feb', markersize=8)
for r in width_results:
    ax1.annotate(f"h={r['h']}", (r['W'], r['h']), textcoords="offset points", xytext=(0, 8), fontsize=8, ha='center')
ax1.set_xlabel('domain width W   [f(x)=x(W-x) on [0,W], height grows naturally as W²/4]')
ax1.set_ylabel('minimum hidden_size to reach avg train loss < 0.002')
ax1.set_title('Width sweep')

As_ = [r['A'] for r in height_results]
ahs = [r['h'] for r in height_results]
ax2.plot(As_, ahs, 'o-', color='#da3633', markersize=8)
for r in height_results:
    ax2.annotate(f"h={r['h']}", (r['A'], r['h']), textcoords="offset points", xytext=(0, 8), fontsize=8, ha='center')
ax2.set_xscale('log')
ax2.set_xlabel('amplitude A   [f(x)=A*x(1-x) on fixed [0,1], width constant]')
ax2.set_ylabel('minimum hidden_size to reach avg train loss < 0.002')
ax2.set_title('Height sweep')

plt.suptitle('Does capacity scale with domain width, output height, both, or neither?')
plt.tight_layout()
out_path = "scale_sweep.png"
plt.savefig(out_path, dpi=150)
print(f"\nSaved plot to {out_path}")
