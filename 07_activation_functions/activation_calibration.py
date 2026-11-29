import math
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
from multi_activation import train_with_schedule

def chebyshev_k2(x):
    n = 3
    x_unit = min(1.0, max(-1.0, 2 * x - 1))
    return (math.cos(n * math.acos(x_unit)) + 1) / 2

def power_hard(x):
    return x ** (1/15)

CASES = [("chebyshev k=2 (easy)", chebyshev_k2), ("n=0.067 (hard)", power_hard)]
HIDDEN_SIZE = 15
SEEDS = [1, 2]

CONFIGS = [
    ("tanh, w=(8,15), lr=0.08", dict(activation='tanh', weight_range=(8, 15), base_lr=0.08, decay_every=1500, decay_factor=0.5, total_epochs=6000)),
    ("tanh, w=(2,5), lr=0.02", dict(activation='tanh', weight_range=(2, 5), base_lr=0.02, decay_every=1500, decay_factor=0.5, total_epochs=6000)),
    ("relu, w=(8,15), lr=0.08", dict(activation='relu', weight_range=(8, 15), base_lr=0.08, decay_every=1500, decay_factor=0.5, total_epochs=6000)),
    ("relu, w=(1,3), lr=0.01", dict(activation='relu', weight_range=(1, 3), base_lr=0.01, decay_every=1500, decay_factor=0.5, total_epochs=6000)),
    ("relu, w=(1,3), lr=0.003", dict(activation='relu', weight_range=(1, 3), base_lr=0.003, decay_every=1500, decay_factor=0.5, total_epochs=6000)),
]

for case_name, fn in CASES:
    print(f"\n=== {case_name} (hidden_size={HIDDEN_SIZE}) ===")
    for cfg_name, params in CONFIGS:
        losses = [train_with_schedule(fn, HIDDEN_SIZE, seed=s, **params) for s in SEEDS]
        avg = sum(losses) / len(losses)
        print(f"  {cfg_name:<28} avg_loss={avg:.5f}  runs={[round(l,5) if l!=float('inf') else 'DIVERGED' for l in losses]}")
