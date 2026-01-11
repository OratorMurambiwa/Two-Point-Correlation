import numpy as np

def make_uniform(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    pts = rng.random((n, 2))  
    return pts

def make_clusters(n: int, k: int = 3, sigma: float = 0.04, seed: int = 0):
    """
    k clusters, each cluster is a 2D Gaussian around a random center
    """
    rng = np.random.default_rng(seed)

    centers = rng.uniform(0.15, 0.85, size=(k, 2))  
    counts = np.full(k, n // k, dtype=int)
    counts[: (n % k)] += 1

    pts = []
    for i in range(k):
        cloud = centers[i] + rng.normal(0.0, sigma, size=(counts[i], 2))
        pts.append(cloud)

    pts = np.vstack(pts)
    pts = np.clip(pts, 0.0, 1.0)
    return pts

def make_mixed(n: int, k: int = 3, cluster_frac: float = 0.7, sigma: float = 0.04, seed: int = 0):
    """
    Some points in clusters, the rest uniform background.
    """
    rng = np.random.default_rng(seed)
    n_cluster = int(n * cluster_frac)
    n_bg = n - n_cluster

    clustered = make_clusters(n_cluster, k=k, sigma=sigma, seed=seed)
    bg = make_uniform(n_bg, seed=seed + 999)

    pts = np.vstack([clustered, bg])
    rng.shuffle(pts)
    return pts
