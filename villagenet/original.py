"""VillageNet following the published five-step algorithm."""

from __future__ import annotations

import time

import numpy as np
from sklearn.cluster import KMeans

from .walk_likelihood import WalkLikelihoodCommunityFinder


def build_inter_village_graph(
    X: np.ndarray,
    village_labels: np.ndarray,
    centroids: np.ndarray,
    nu: int,
    eta: int,
    weight_method: str = "discrete",
) -> np.ndarray:
    """Build the symmetric graph from points closest to village boundaries."""
    if weight_method not in {"discrete", "continuous"}:
        raise ValueError(f"Unknown weight method: {weight_method}")

    adjacency = np.zeros((nu, nu), dtype=np.float64)
    point_centroids = centroids[village_labels]

    for village in range(nu):
        outside = np.flatnonzero(village_labels != village)
        if outside.size == 0:
            continue

        outside_points = X[outside]
        other_centroids = point_centroids[outside]
        centroid_directions = other_centroids - centroids[village]
        direction_lengths = np.linalg.norm(
            centroid_directions, axis=1, keepdims=True
        )
        valid_directions = direction_lengths[:, 0] > np.finfo(np.float64).eps
        if not np.any(valid_directions):
            continue

        outside = outside[valid_directions]
        outside_points = outside_points[valid_directions]
        centroid_directions = centroid_directions[valid_directions]
        direction_lengths = direction_lengths[valid_directions]
        unit_directions = centroid_directions / direction_lengths
        midpoints = 0.5 * (centroids[village] + point_centroids[outside])
        boundary_distances = np.abs(
            np.sum((outside_points - midpoints) * unit_directions, axis=1)
        )

        selected_count = min(eta, len(boundary_distances))
        if selected_count == 0:
            continue
        selected = np.argpartition(
            boundary_distances, selected_count - 1
        )[:selected_count]
        selected_villages = village_labels[outside[selected]]

        if weight_method == "discrete":
            connected, counts = np.unique(
                selected_villages, return_counts=True
            )
            for other_village, count in zip(connected, counts):
                adjacency[village, other_village] += count
                adjacency[other_village, village] += count
        else:
            distances = boundary_distances[selected]
            sigma = np.median(distances) + 1e-8
            weights = np.exp(-(distances**2) / (2.0 * sigma**2))
            for other_village, weight in zip(selected_villages, weights):
                adjacency[village, other_village] += weight
                adjacency[other_village, village] += weight

    np.fill_diagonal(adjacency, 0.0)
    return adjacency


class OriginalVillageNet:
    """Paper-form VillageNet: random K-Means, discrete graph, and WLCF."""

    def __init__(
        self,
        nu: int | None = None,
        eta: int = 30,
        random_state: int = 13,
        max_iter: int = 20,
    ) -> None:
        if nu is not None and nu < 2:
            raise ValueError("nu must be at least 2")
        if eta < 1:
            raise ValueError("eta must be at least 1")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")

        self.nu = nu
        self.eta = eta
        self.random_state = random_state
        self.max_iter = max_iter
        self.labels_ = np.array([], dtype=int)
        self.n_clusters_ = 0
        self.step_times_: dict[str, float] = {}
        self.total_time_ = 0.0

    def _step1_coarse_graining(
        self,
        X: np.ndarray,
        nu: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        model = KMeans(
            n_clusters=nu,
            init="random",
            n_init=1,
            max_iter=self.max_iter,
            algorithm="lloyd",
            random_state=self.random_state,
        )
        labels = model.fit_predict(X)
        return labels, model.cluster_centers_

    def _step2_and_3_inter_village_graph(
        self,
        X: np.ndarray,
        village_labels: np.ndarray,
        centroids: np.ndarray,
        nu: int,
        eta: int,
    ) -> np.ndarray:
        return build_inter_village_graph(
            X,
            village_labels,
            centroids,
            nu,
            eta,
            weight_method="discrete",
        )

    def _step4_community_detection(self, adjacency: np.ndarray) -> np.ndarray:
        model = WalkLikelihoodCommunityFinder(random_state=self.random_state)
        return model.fit_predict(adjacency)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array")
        if X.shape[0] < 2 or X.shape[1] < 1:
            raise ValueError("X must contain at least two rows and one feature")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")

        n_samples = X.shape[0]
        nu = self.nu if self.nu is not None else max(2, min(n_samples // 10, 500))
        if nu > n_samples:
            raise ValueError("nu cannot exceed the number of samples")
        eta = min(self.eta, n_samples - 1)

        started = time.perf_counter()
        step_started = time.perf_counter()
        village_labels, centroids = self._step1_coarse_graining(X, nu)
        self.step_times_["step1_villages"] = time.perf_counter() - step_started

        step_started = time.perf_counter()
        adjacency = self._step2_and_3_inter_village_graph(
            X, village_labels, centroids, nu, eta
        )
        self.step_times_["step2_3_graph"] = time.perf_counter() - step_started

        step_started = time.perf_counter()
        village_communities = self._step4_community_detection(adjacency)
        self.step_times_["step4_community"] = time.perf_counter() - step_started

        step_started = time.perf_counter()
        self.labels_ = np.unique(
            village_communities[village_labels], return_inverse=True
        )[1].astype(int)
        self.n_clusters_ = len(np.unique(self.labels_))
        self.step_times_["step5_merging"] = time.perf_counter() - step_started
        self.total_time_ = time.perf_counter() - started
        return self.labels_.copy()
