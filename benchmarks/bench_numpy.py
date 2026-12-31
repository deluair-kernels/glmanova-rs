import sys
from time import perf_counter_ns
import numpy as np

path, batches, reps = sys.argv[1:]
a, b, y = np.loadtxt(path, skiprows=1, delimiter=",", unpack=True)
y = np.ascontiguousarray(y)
offset = np.flatnonzero(np.r_[True, np.diff(2 * a + b) != 0])
n = np.diff(np.r_[offset, len(y)])
df, de = len(n) // 2 - 1, len(y) - len(n)


def fit():
    means = np.add.reduceat(y, offset) / n
    residual = y - np.repeat(means, n)
    mse = (residual @ residual) / de
    delta = means[1::2] - means[::2]
    w = 1 / (1 / n[::2] + 1 / n[1::2])
    f = np.sum(w * (delta - np.average(delta, weights=w)) ** 2) / df / mse
    return f, mse, df, de


print(*fit())
for _ in range(int(batches)):
    start = perf_counter_ns()
    for _ in range(int(reps)):
        fit()
    print((perf_counter_ns() - start) * 1e-6 / int(reps))
