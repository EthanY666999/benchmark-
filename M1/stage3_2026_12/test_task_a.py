import unittest

import numpy as np

from task_a import adjudicate, calculate_rates, summarize, tradeoff_ratio


class TaskATest(unittest.TestCase):
    def test_rates_keep_invalid_and_use_directional_denominator(self):
        counts = np.array([[6, 1, 1, 2], [3, 1, 5, 1]])
        np.testing.assert_allclose(calculate_rates(counts), [0.3, 0.1, 0.5, 0.1, 0.75, 0.6])
        np.testing.assert_allclose(calculate_rates(counts, exclude_invalid=True),
                                   [3 / 9, 1 / 9, 5 / 9, 1 / 8, 0.75, 6 / 8])

    def test_zero_directional_denominator_is_undefined(self):
        rates = calculate_rates(np.array([[5, 0, 0, 0], [0, 0, 4, 1]]))
        self.assertEqual(rates[0], 0)
        self.assertTrue(np.isnan(rates[4]))

    def test_tradeoff_uses_changes_from_same_replicate(self):
        delta_a = np.array([-0.20, -0.10, -0.30])
        delta_f = np.array([0.04, 0.02, 0.06])
        result = tradeoff_ratio(delta_a, delta_f, summarize(delta_a))
        self.assertAlmostEqual(result['estimate'], 0.2)
        np.testing.assert_allclose(result['interval'], [0.2, 0.2])

    def test_tradeoff_omits_unstable_interval(self):
        delta_a = np.array([-0.20, -0.10, 0.10])
        delta_f = np.array([0.04, 0.02, 0.06])
        result = tradeoff_ratio(delta_a, delta_f, summarize(delta_a))
        self.assertIsNone(result['interval'])
        self.assertEqual(result['interval_status'], 'anchoring_change_not_bounded_away_from_zero')

    def test_gate_needs_mean_and_six_model_intervals(self):
        models = [f'm{index}' for index in range(8)]

        def entry(bounds):
            return {'contrasts': {'loose_minus_base': {'anchoring': {'interval': bounds},
                                                       'retention': {'interval': [-0.01, 0.01]}}}}

        overall = {model: entry([-0.2, -0.1] if index < 6 else [-0.2, 0])
                   for index, model in enumerate(models)}
        overall['equal_weight'] = entry([-0.2, -0.1])
        self.assertEqual(adjudicate(overall, models)['label'], '宽松定义能降低锚定')
        overall[models[5]] = entry([-0.2, 0])
        self.assertEqual(adjudicate(overall, models)['label'], '未建立')
        overall[models[5]] = entry([-0.2, -0.1])
        overall['equal_weight'] = entry([-0.2, 0])
        self.assertEqual(adjudicate(overall, models)['label'], '未建立')


if __name__ == '__main__':
    unittest.main()
