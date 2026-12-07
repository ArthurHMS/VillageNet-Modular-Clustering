"""Walk-likelihood community detection based on Ballal et al. (2022).

Reference: "Network community detection and clustering with random walks",
Physical Review Research 4, 043117, DOI: 10.1103/PhysRevResearch.4.043117.
The article is licensed under CC BY 4.0. This is an independent implementation
of the published WLA/WLCF description, not a copy of the authors' source code.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import normalized_mutual_info_score


class WalkLikelihoodCommunityFinder:
    """Infer communities from a symmetric, non-negative weighted adjacency matrix."""

    def __init__(
        self,
        random_state: int = 13,
        l_max: int = 8,
        max_iter_wla: int = 15,
        max_iter_wlcf: int = 20,
        nmi_threshold: float = 0.99,
        modularity_tolerance: float = 0.01,
    ) -> None:
        if l_max < 1:
            raise ValueError("l_max must be at least 1")
        if max_iter_wla < 1 or max_iter_wlcf < 1:
            raise ValueError("iteration limits must be at least 1")
        if not 0.0 <= nmi_threshold <= 1.0:
            raise ValueError("nmi_threshold must be between 0 and 1")
        if modularity_tolerance < 0:
            raise ValueError("modularity_tolerance cannot be negative")

        self.random_state = random_state
        self.l_max = l_max
        self.max_iter_wla = max_iter_wla
        self.max_iter_wlcf = max_iter_wlcf
        self.nmi_threshold = nmi_threshold
        self.modularity_tolerance = modularity_tolerance
        self.labels_: np.ndarray | None = None

    def fit_predict(self, adjacency: np.ndarray) -> np.ndarray:
        """Return WLCF community IDs for each graph node."""
        graph = np.asarray(adjacency, dtype=np.float64)
        if graph.ndim != 2 or graph.shape[0] != graph.shape[1]:
            raise ValueError("adjacency must be a square matrix")
        if graph.shape[0] == 0:
            raise ValueError("adjacency must contain at least one node")
        if not np.all(np.isfinite(graph)):
            raise ValueError("adjacency must contain only finite values")
        if np.any(graph < 0):
            raise ValueError("adjacency weights cannot be negative")
        if not np.allclose(graph, graph.T, rtol=1e-10, atol=1e-12):
            raise ValueError("adjacency must be symmetric")

        graph = graph.copy()
        np.fill_diagonal(graph, 0.0)
        n_nodes = graph.shape[0]
        degree = graph.sum(axis=1)
        if n_nodes == 1 or degree.sum() == 0:
            self.labels_ = np.zeros(n_nodes, dtype=int)
            return self.labels_.copy()

        rng = np.random.default_rng(self.random_state)
        labels = np.zeros(n_nodes, dtype=int)
        active = {0}
        previous_modularity = self._modularity(graph, labels, degree)

        for _ in range(self.max_iter_wlcf):
            previous_labels = labels.copy()
            labels, active = self._bifurcate(labels, active, rng)

            while True:
                labels = self._walk_likelihood_refinement(graph, labels, degree)
                labels, merged = self._merge_best_pair(graph, labels, degree)
                if not merged:
                    break

            modularity = self._modularity(graph, labels, degree)
            if previous_modularity - modularity > self.modularity_tolerance:
                labels = previous_labels
                break

            active = self._find_active_communities(labels, previous_labels)
            same_count = len(np.unique(labels)) == len(np.unique(previous_labels))
            stable = (
                normalized_mutual_info_score(labels, previous_labels)
                > self.nmi_threshold
            )
            if (stable and same_count) or not active:
                break

            previous_modularity = modularity

        self.labels_ = self._relabel(labels)
        return self.labels_.copy()

    def _walk_likelihood_refinement(
        self,
        adjacency: np.ndarray,
        labels: np.ndarray,
        degree: np.ndarray,
    ) -> np.ndarray:
        labels = self._relabel(labels)
        isolated = degree == 0
        safe_degree = np.where(isolated, 1.0, degree)
        n_nodes = len(labels)

        for _ in range(self.max_iter_wla):
            previous = labels.copy()
            n_communities = len(np.unique(labels))
            membership = np.eye(n_communities, dtype=np.float64)[labels]
            community_volume = degree @ membership

            term = adjacency @ membership
            visits = term.copy()
            for _ in range(1, self.l_max):
                term = adjacency @ (term / safe_degree[:, None])
                visits += term

            transition_counts = visits.T @ membership
            transition_counts = np.divide(
                transition_counts,
                community_volume[None, :],
                out=np.zeros_like(transition_counts),
                where=community_volume[None, :] > 0,
            )

            diagonal = np.diag(transition_counts)
            relative_walks = np.divide(
                1.0,
                diagonal,
                out=np.zeros_like(diagonal),
                where=diagonal > np.finfo(np.float64).eps,
            )
            log_counts = np.log(
                np.maximum(transition_counts, np.finfo(np.float64).eps)
            )
            scores = visits @ (relative_walks[:, None] * log_counts)
            scores -= np.outer(
                degree,
                np.sum(relative_walks[:, None] * transition_counts, axis=0),
            )

            labels = np.argmax(scores, axis=1)
            labels[isolated] = previous[isolated]
            labels = self._relabel(labels)
            if (
                normalized_mutual_info_score(labels, previous)
                > self.nmi_threshold
            ):
                break

        return labels

    @staticmethod
    def _bifurcate(
        labels: np.ndarray,
        active: set[int],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, set[int]]:
        result = np.empty_like(labels)
        next_label = 0
        new_active: set[int] = set()

        for community in np.unique(labels):
            nodes = np.flatnonzero(labels == community)
            if community not in active or len(nodes) < 2:
                result[nodes] = next_label
                next_label += 1
                continue

            split = rng.random(len(nodes)) < 0.5
            if split.all() or not split.any():
                split[rng.integers(len(nodes))] = not split[0]
            result[nodes[~split]] = next_label
            new_active.add(next_label)
            next_label += 1
            result[nodes[split]] = next_label
            new_active.add(next_label)
            next_label += 1

        return result, new_active

    @staticmethod
    def _merge_best_pair(
        adjacency: np.ndarray,
        labels: np.ndarray,
        degree: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        labels = WalkLikelihoodCommunityFinder._relabel(labels)
        n_communities = len(np.unique(labels))
        total_weight = degree.sum()
        if n_communities < 2 or total_weight <= 0:
            return labels, False

        membership = np.eye(n_communities, dtype=np.float64)[labels]
        between_weights = membership.T @ adjacency @ membership
        volumes = degree @ membership
        gains = 2.0 * (
            between_weights / total_weight
            - np.outer(volumes, volumes) / (total_weight**2)
        )
        np.fill_diagonal(gains, -np.inf)
        gains = np.triu(gains, k=1)
        first, second = np.unravel_index(np.argmax(gains), gains.shape)
        if gains[first, second] <= 0:
            return labels, False

        labels[labels == second] = first
        return WalkLikelihoodCommunityFinder._relabel(labels), True

    @staticmethod
    def _modularity(
        adjacency: np.ndarray,
        labels: np.ndarray,
        degree: np.ndarray,
    ) -> float:
        total_weight = degree.sum()
        if total_weight <= 0:
            return 0.0
        membership = np.eye(len(np.unique(labels)), dtype=np.float64)[
            WalkLikelihoodCommunityFinder._relabel(labels)
        ]
        internal = np.trace(membership.T @ adjacency @ membership)
        volumes = degree @ membership
        return float(internal / total_weight - np.sum((volumes / total_weight) ** 2))

    @staticmethod
    def _find_active_communities(
        labels: np.ndarray,
        previous_labels: np.ndarray,
    ) -> set[int]:
        active: set[int] = set()
        for community in np.unique(labels):
            current_nodes = labels == community
            if current_nodes.sum() < 2:
                continue
            matched = False
            for previous in np.unique(previous_labels):
                previous_nodes = previous_labels == previous
                overlap = np.count_nonzero(current_nodes & previous_nodes)
                error = 1.0 - (
                    2.0 * overlap / (current_nodes.sum() + previous_nodes.sum())
                )
                if error < 0.01:
                    matched = True
                    break
            if not matched:
                active.add(int(community))
        return active

    @staticmethod
    def _relabel(labels: np.ndarray) -> np.ndarray:
        return np.unique(labels, return_inverse=True)[1].astype(int)
