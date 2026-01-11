from __future__ import annotations

import os
import time
import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor

from data_gen import make_uniform, make_clusters, make_mixed


# Configuration
MODE = "mixed"   # "uniform" | "clusters" | "mixed"
N = 30000
SEED = 0

# Histogram bins
R_MAX = 1.5
N_BINS = 60

# Parallel settings
WORKERS = max(1, (os.cpu_count() or 2) - 1)
CHUNKS = WORKERS * 4  


# Point generation
def generate_points(mode: str, n: int, seed: int) -> np.ndarray:
    if mode == "uniform":
        return make_uniform(n, seed=seed)
    if mode == "clusters":
        return make_clusters(n, k=3, sigma=0.03, seed=seed)
    if mode == "mixed":
        return make_mixed(n, k=3, cluster_frac=0.7, sigma=0.03, seed=seed)
    raise ValueError("Unknown MODE")


# Serial histogram
def pair_hist_serial(points: np.ndarray, r_max: float, n_bins: int) -> np.ndarray:
    edges = np.linspace(0.0, r_max, n_bins + 1)
    hist = np.zeros(n_bins, dtype=np.int64)

    n = points.shape[0]
    for i in range(n):
        dx = points[i + 1 :, 0] - points[i, 0]
        dy = points[i + 1 :, 1] - points[i, 1]
        d = np.sqrt(dx * dx + dy * dy)

        h, _ = np.histogram(d, bins=edges)
        hist += h.astype(np.int64)

    return hist



# Parallel histogram helpers
def _worker_hist(args):
    points, i_start, i_end, edges = args
    hist_local = np.zeros(len(edges) - 1, dtype=np.int64)

    n = points.shape[0]
    for i in range(i_start, i_end):
        if i + 1 >= n:
            break
        dx = points[i + 1 :, 0] - points[i, 0]
        dy = points[i + 1 :, 1] - points[i, 1]
        d = np.sqrt(dx * dx + dy * dy)

        h, _ = np.histogram(d, bins=edges)
        hist_local += h.astype(np.int64)

    return hist_local


def pair_hist_parallel(points: np.ndarray, r_max: float, n_bins: int,
                       workers: int, chunks: int) -> np.ndarray:
    edges = np.linspace(0.0, r_max, n_bins + 1)
    n = points.shape[0]

    chunk_size = max(1, (n // chunks))
    ranges = []
    start = 0
    while start < n:
        end = min(n, start + chunk_size)
        ranges.append((start, end))
        start = end

    tasks = [(points, a, b, edges) for (a, b) in ranges]

    hist = np.zeros(n_bins, dtype=np.int64)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(_worker_hist, tasks):
            hist += part

    return hist


# Plotting
def plot_hist(hist_serial: np.ndarray, hist_parallel: np.ndarray,
              r_max: float, n_bins: int, title: str) -> None:
    edges = np.linspace(0.0, r_max, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    plt.figure()
    plt.plot(centers, hist_serial, label="serial")
    plt.plot(centers, hist_parallel, "--", label="parallel")
    plt.title(title)
    plt.xlabel("distance r")
    plt.ylabel("pair count in bin")
    plt.legend()
    plt.tight_layout()
    plt.show()

# Main
def main() -> None:
    points = generate_points(MODE, N, SEED)

    t0 = time.time()
    hs = pair_hist_serial(points, R_MAX, N_BINS)
    t1 = time.time()

    t2 = time.time()
    hp = pair_hist_parallel(points, R_MAX, N_BINS, workers=WORKERS, chunks=CHUNKS)
    t3 = time.time()

    serial_s = t1 - t0
    parallel_s = t3 - t2
    speedup = serial_s / parallel_s if parallel_s > 0 else float("inf")

    print(f"MODE={MODE} N={N} bins={N_BINS} r_max={R_MAX}")
    print(f"Serial:   {serial_s:.3f}s")
    print(f"Parallel: {parallel_s:.3f}s  (workers={WORKERS}, chunks={CHUNKS})")
    print(f"Speedup:  {speedup:.2f}x")

    plot_hist(hs, hp, R_MAX, N_BINS, title=f"Simplified Two-Point Pair Distance Histogram ({MODE})")


if __name__ == "__main__":
    main()
