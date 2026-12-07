import unittest

import numpy as np
from sklearn.datasets import load_wine
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from villagenet import (
    ModularVillageNet,
    OriginalVillageNet,
    WalkLikelihoodCommunityFinder,
    build_inter_village_graph,
)


class WalkLikelihoodTests(unittest.TestCase):
    def test_wlcf_recovers_two_disconnected_cliques(self):
        adjacency = np.zeros((6, 6), dtype=float)
        adjacency[:3, :3] = 1.0
        adjacency[3:, 3:] = 1.0
        np.fill_diagonal(adjacency, 0.0)

        labels = WalkLikelihoodCommunityFinder(random_state=7).fit_predict(
            adjacency
        )

        expected = np.array([0, 0, 0, 1, 1, 1])
        self.assertEqual(adjusted_rand_score(expected, labels), 1.0)

    def test_wlcf_returns_one_cluster_for_edgeless_graph(self):
        labels = WalkLikelihoodCommunityFinder().fit_predict(
            np.zeros((4, 4))
        )

        np.testing.assert_array_equal(labels, np.zeros(4, dtype=int))


class VillageNetTests(unittest.TestCase):
    def test_boundary_graph_counts_all_available_exterior_points(self):
        X = np.arange(5, dtype=float).reshape(-1, 1)
        village_labels = np.array([0, 0, 0, 0, 1])
        centroids = np.array([[1.5], [4.0]])

        adjacency = build_inter_village_graph(
            X,
            village_labels,
            centroids,
            nu=2,
            eta=30,
        )

        self.assertEqual(adjacency[0, 1], 5.0)
        self.assertEqual(adjacency[1, 0], 5.0)
        self.assertTrue(np.allclose(adjacency, adjacency.T))

    def test_original_and_modular_reference_partitions_match(self):
        X, _ = load_wine(return_X_y=True)
        X = StandardScaler().fit_transform(X)

        original = OriginalVillageNet(random_state=13)
        modular = ModularVillageNet(
            random_state=13,
            village_method="kmeans_random",
            weight_method="discrete",
            community_method="wlcf",
        )

        original_labels = original.fit_predict(X)
        modular_labels = modular.fit_predict(X)

        np.testing.assert_array_equal(original_labels, modular_labels)
        self.assertEqual(original.n_clusters_, modular.n_clusters_)


if __name__ == "__main__":
    unittest.main()
