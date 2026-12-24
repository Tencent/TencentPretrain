import unittest

from finetune.run_dbqa import mean_reciprocal_rank


class DBQARankingTest(unittest.TestCase):
    def test_ties_use_candidate_order_and_one_rank_per_question(self):
        groups = [("q1", [1], [0.7, 0.7]), ("q2", [0], [0.8, 0.2])]
        self.assertEqual(mean_reciprocal_rank(groups), 0.75)

    def test_missing_and_multiple_answers(self):
        groups = [("q1", [], [0.4]), ("q2", [0, 2], [0.3, 0.9, 0.8])]
        self.assertEqual(mean_reciprocal_rank(groups), 0.25)
