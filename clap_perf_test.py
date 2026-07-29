"""
Deterministic benchmark harness for the Madgwick MARG update hot loop.

Exercises Madgwick.updateMARG in a sequential loop (as done by
Madgwick._compute_all for a full IMU+MARG dataset), using a fixed,
deterministic synthetic dataset (seeded RNG, no wall-clock dependence).

Prints exactly one line: PERF_TIME_SEC=<float seconds>
"""
import time
import numpy as np

from ahrs.filters.madgwick import Madgwick

N_SAMPLES = 20000
SEED = 42


def build_dataset(n_samples: int, seed: int):
    rng = np.random.default_rng(seed)
    # Small, physically plausible synthetic gyroscope/accelerometer/
    # magnetometer samples. Values are deterministic given the fixed seed.
    gyr = rng.normal(loc=0.0, scale=0.05, size=(n_samples, 3))
    acc = rng.normal(loc=0.0, scale=0.05, size=(n_samples, 3)) + np.array([0.0, 0.0, 9.81])
    mag = rng.normal(loc=0.0, scale=1.0, size=(n_samples, 3)) + np.array([20.0, 5.0, -40.0])
    return gyr, acc, mag


def run_benchmark(n_samples: int, seed: int) -> float:
    gyr, acc, mag = build_dataset(n_samples, seed)

    madgwick = Madgwick()
    q = np.array([1.0, 0.0, 0.0, 0.0])

    start = time.perf_counter()
    for i in range(n_samples):
        q = madgwick.updateMARG(q, gyr[i], acc[i], mag[i])
    elapsed = time.perf_counter() - start

    # Basic sanity check: quaternion should stay normalized and finite.
    assert np.all(np.isfinite(q))
    assert abs(np.linalg.norm(q) - 1.0) < 1e-6

    return elapsed


if __name__ == "__main__":
    elapsed = run_benchmark(N_SAMPLES, SEED)
    print(f"PERF_TIME_SEC={elapsed:.6f}")
