import numpy as np

def pair_distance_histogram(points: np.ndarray, bins: int = 50, r_max: float = None):
    
    n, dim = points.shape

    if r_max is None:
        r_max = np.sqrt(dim)

    edges = np.linspace(0.0, r_max, bins + 1, dtype=np.float64)
    hist = np.zeros(bins, dtype=np.int64)

    for i in range(n):
        for j in range(i + 1, n):
            d = np.linalg.norm(points[i] - points[j])
            if d < r_max:
                k = np.searchsorted(edges, d, side="right") - 1
                if 0 <= k < bins:
                    hist[k] += 1

    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, hist, edges

from numba import njit, prange

@njit(parallel=True, fastmath=True)
def _hist_numba(points: np.ndarray, edges: np.ndarray) -> np.ndarray:
    n = points.shape[0]
    bins = edges.shape[0] - 1
    hist_private = np.zeros((bins, 0), dtype=np.int64)  


    hist = np.zeros(bins, dtype=np.int64)

    r_max = edges[-1]
    for i in prange(n):
        for j in range(i + 1, n):
            dx = points[i, 0] - points[j, 0]
            dy = points[i, 1] - points[j, 1]
            d = (dx * dx + dy * dy) ** 0.5

            if d < r_max:
    
                k = np.searchsorted(edges, d) - 1
                if 0 <= k < bins:
                    hist[k] += 1

    return hist

def pair_distance_histogram_parallel(points: np.ndarray, bins: int = 50, r_max: float = None):
    n, dim = points.shape
    if dim != 2:
        raise ValueError("Parallel version currently supports dim=2.")

    if r_max is None:
        r_max = np.sqrt(dim)

    edges = np.linspace(0.0, r_max, bins + 1, dtype=np.float64)
    hist = _hist_numba(points, edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, hist, edges
