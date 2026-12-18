"""Независимые проверки на маленьких матрицах. Запуск из hw2: python -m unittest."""
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from models.data import Feedback, split
from models.graph import pagerank, top_indices
from models.metrics import eligible, evaluate, grouped_ndcg, recommend
from models.personal import rerank
from models.ranking import edge_counts, shortlist


def binary(rows):
    return csr_matrix(rows, dtype=np.int8)


class TestPipeline(unittest.TestCase):
    def test_denominator_includes_missing_candidates(self):
        # Одна из трёх целей найдена на второй позиции.
        target = binary([[0, 0, 1, 1, 1]])
        seen = binary([[1, 0, 0, 0, 0]])
        out = evaluate(np.array([[1, 2, -1]]), np.array([0]), target, seen, 3)
        discount = 1 / np.log2(3)
        self.assertAlmostEqual(out["Recall@3"].iat[0], 1 / 3)
        self.assertAlmostEqual(out["NDCG@3"].iat[0], discount / (1 + discount + .5))

    def test_exclusions(self):
        anchors = binary([[1, 0], [0, 0], [1, 0]])
        targets = binary([[0, 1], [0, 1], [1, 0]])
        users, _, log = eligible(anchors, anchors, targets, total_targets=4)
        np.testing.assert_array_equal(users, [0])
        for key in ["Уже известны", "Без опоры", "Вне каталога", "Цели в оценке"]:
            self.assertEqual(log[key], 1)

    def test_group_orders_ignore_unjudged(self):
        anchors = binary([[1, 0, 0, 0]])
        observed = binary([[0, 1, 1, 0]])
        pos = binary([[0, 0, 1, 0]])
        ids = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
        scores = {"first": np.tile([1., 2., 3.], (4, 1)), "last": -ids.astype(float)}
        table, groups = grouped_ndcg(anchors, pos, observed, ids, ids >= 0, scores)
        np.testing.assert_array_equal(groups, [1, 1, 1])
        np.testing.assert_allclose(table.iloc[:, 1], [1., 1 / np.log2(3)])

    def test_merge_and_filter_seen(self):
        anchors = binary([[1, 1, 0, 0]])
        seen = binary([[1, 1, 0, 1]])
        ids = np.array([[2, 3], [3, 2], [0, 1], [0, 1]])
        scores = np.array([[.4, .6], [.5, .4], [.1, .2], [.1, .2]])
        out = recommend(anchors, seen, ids, ids >= 0, scores, 2)
        np.testing.assert_array_equal(out, [[2, -1]])
        np.testing.assert_array_equal(shortlist(ids, scores, .5).sum(axis=1), 1)
        np.testing.assert_array_equal(rerank(out, np.array([[.1, 1.]]), 2), out)
        np.testing.assert_array_equal(top_indices(np.array([2., 2., 4.]), 2), [2, 0])

    def test_split_and_graph(self):
        raw = binary([[1, 1, 1, 1, 1]] * 150)
        train = Feedback(raw, raw)
        h, f, v = split(train, 42, [.6, .2, .2])
        self.assertEqual(((h + f + v).obs != raw).nnz, 0)
        self.assertEqual((h.obs != split(train, 42, [.6, .2, .2])[0].obs).nnz, 0)
        # 150 совместных оценок не должны переполнить int8.
        ids = np.array([[1], [0], [3], [4], [2]])
        np.testing.assert_array_equal(edge_counts(raw, raw, ids), np.full((5, 1), 150))
        np.testing.assert_allclose(pagerank(ids, np.ones_like(ids)), np.full(5, .2))


if __name__ == "__main__":
    unittest.main()
