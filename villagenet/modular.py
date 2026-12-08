"""Modular VillageNet variants built on the paper-form baseline."""

from __future__ import annotations

import random

import igraph as ig
import leidenalg
import numpy as np
from infomap import Infomap
from scipy.sparse.csgraph import laplacian
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans, MiniBatchKMeans, SpectralClustering

from .original import OriginalVillageNet, build_inter_village_graph
from .walk_likelihood import WalkLikelihoodCommunityFinder


def _alternate_kmedoids(
    X: np.ndarray,
    n_clusters: int,
    max_iter: int = 100,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Alternate nearest-medoid assignment with within-cluster medoid updates."""
    rng = np.random.default_rng(random_state)
    medoids = X[rng.choice(len(X), size=n_clusters, replace=False)].copy()

    for _ in range(max_iter):
        distances = cdist(X, medoids, metric="euclidean")
        labels = np.argmin(distances, axis=1)
        updated = medoids.copy()
        for cluster in range(n_clusters):
            points = X[labels == cluster]
            if len(points):
                intra_distances = cdist(points, points, metric="euclidean")
                updated[cluster] = points[np.argmin(intra_distances.sum(axis=1))]
        if np.array_equal(medoids, updated):
            break
        medoids = updated

    labels = np.argmin(cdist(X, medoids, metric="euclidean"), axis=1)
    return labels, medoids


def _estimate_k_eigengap(adjacency: np.ndarray, max_k: int = 25) -> int:
    n_nodes = adjacency.shape[0]
    max_k = min(max_k, n_nodes - 1)
    if max_k < 2:
        return 1

    eigenvalues = np.linalg.eigvalsh(laplacian(adjacency, normed=True))
    gaps = np.diff(np.sort(np.real(eigenvalues))[1 : max_k + 1])
    return int(np.argmax(gaps) + 2) if len(gaps) else 2


class ModularVillageNet(OriginalVillageNet):
    """VillageNet with replaceable village, edge-weight, and community modules."""

    def __init__(
        self,
        nu: int | None = None,
        eta: int = 30,
        village_method: str = "kmeans_random",
        weight_method: str = "discrete",
        community_method: str = "wlcf",
        random_state: int = 13,
    ) -> None:
        super().__init__(nu=nu, eta=eta, random_state=random_state)
        if village_method not in {
            "kmeans_random",
            "kmeans++",
            "minibatch",
            "kmedoids",
        }:
            raise ValueError(f"Unknown village method: {village_method}")
        if weight_method not in {"discrete", "continuous"}:
            raise ValueError(f"Unknown weight method: {weight_method}")
        if community_method not in {
            "wlcf",
            "leiden",
            "spectral",
            "infomap",
            "louvain_igraph",
        }:
            raise ValueError(f"Unknown community method: {community_method}")

        self.village_method = village_method
        self.weight_method = weight_method
        self.community_method = community_method

    def _step1_coarse_graining(
        self,
        X: np.ndarray,
        nu: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.village_method == "kmeans_random":
            return super()._step1_coarse_graining(X, nu)
        if self.village_method == "kmeans++":
            model = KMeans(
                n_clusters=nu,
                init="k-means++",
                n_init=10,
                random_state=self.random_state,
            )
            labels = model.fit_predict(X)
            return labels, model.cluster_centers_
        if self.village_method == "minibatch":
            model = MiniBatchKMeans(
                n_clusters=nu,
                init="k-means++",
                n_init=3,
                batch_size=1024,
                random_state=self.random_state,
            )
            labels = model.fit_predict(X)
            return labels, model.cluster_centers_
        return _alternate_kmedoids(
            X, n_clusters=nu, random_state=self.random_state
        )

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
            weight_method=self.weight_method,
        )

    def _step4_community_detection(self, adjacency: np.ndarray) -> np.ndarray:
        if self.community_method == "wlcf":
            return WalkLikelihoodCommunityFinder(
                random_state=self.random_state
            ).fit_predict(adjacency)

        nu = adjacency.shape[0]
        sources, targets = np.nonzero(np.triu(adjacency, k=1))
        if len(sources) == 0:
            return np.arange(nu, dtype=int)

        if self.community_method in {"leiden", "louvain_igraph"}:
            graph = ig.Graph(
                n=nu,
                edges=list(zip(sources.tolist(), targets.tolist())),
                directed=False,
            )
            graph.es["weight"] = adjacency[sources, targets].tolist()
            if self.community_method == "leiden":
                partition = leidenalg.find_partition(
                    graph,
                    leidenalg.ModularityVertexPartition,
                    weights="weight",
                    seed=self.random_state,
                )
            else:
                ig.set_random_number_generator(random.Random(self.random_state))
                partition = graph.community_multilevel(weights="weight")
            return np.asarray(getattr(partition, "membership"), dtype=int)

        if self.community_method == "infomap":
            model = Infomap(
                f"--two-level --silent --seed {self.random_state}"
            )
            for source, target in zip(sources, targets):
                model.add_link(
                    int(source),
                    int(target),
                    float(adjacency[source, target]),
                )
            result = model.run()
            labels = np.full(nu, -1, dtype=int)
            for node in result.nodes():
                labels[node.node_id] = node.module_id
            next_label = int(labels.max()) + 1
            for node_id in np.flatnonzero(labels == -1):
                labels[node_id] = next_label
                next_label += 1
            return np.unique(labels, return_inverse=True)[1].astype(int)

        estimated_k = _estimate_k_eigengap(adjacency)
        if estimated_k <= 1:
            return np.zeros(nu, dtype=int)
        model = SpectralClustering(
            n_clusters=estimated_k,
            affinity="precomputed",
            assign_labels="kmeans",
            random_state=self.random_state,
        )
        return model.fit_predict(adjacency + 1e-6 * np.eye(nu))
