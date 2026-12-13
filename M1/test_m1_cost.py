"""Offline checks for rate selection, cache counts and budget reconciliation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from m1_cost import calculate, quote_attempt, tariff_tier, timestamp


CATALOG = json.loads(Path(__file__).with_name('MODEL_PRICES.json').read_text(encoding='utf-8'))


class CostTests(unittest.TestCase):
    def event(self, model, start, usage, end=None):
        return {'event': 'attempt_finished', 'request_id': 'example', 'attempt': 1,
                'requested_model': model, 'started_at': start, 'ended_at': end or start, 'usage': usage}

    def test_shanghai_weekday_price_boundaries(self):
        model = CATALOG['models']['deepseek-v4.1-flash']
        for instant, expected in (
            ('2026-12-14T08:59:59+08:00', 'off_peak'),
            ('2026-12-14T01:00:00Z', 'peak'),
            ('2026-12-14T12:00:00+08:00', 'off_peak'),
            ('2026-12-14T06:00:00Z', 'peak'),
            ('2026-12-14T18:00:00+08:00', 'off_peak'),
            ('2026-12-13T15:00:00+08:00', 'off_peak'),
        ):
            with self.subTest(instant=instant):
                tier = tariff_tier(model, CATALOG, 100, timestamp(instant))
                self.assertEqual(tier['id'], expected)

    def test_cache_and_reasoning_cost(self):
        row = quote_attempt(self.event('qwen3.8-flash', '2026-12-13T12:00:00Z', {
            'prompt_tokens': 1000, 'completion_tokens': 100,
            'prompt_tokens_details': {'cached_tokens': 100, 'cache_creation_tokens': 200},
            'completion_tokens_details': {'reasoning_tokens': 80},
        }), CATALOG)
        self.assertEqual(row['billed_token_estimate']['input'], 700)
        self.assertEqual(row['billed_token_estimate']['output'], 100)
        self.assertEqual(row['usage_tokens']['reasoning'], 80)
        self.assertEqual(row['estimated_cost_cny'], '0.000519')
        self.assertEqual(row['cost_basis'], 'public_tariff_estimate')

    def test_context_and_unpriced_attempts(self):
        data = '2026-12-13T12:00:00Z'
        for prompt, tier in ((512000, 'context_up_to_512k'), (512001, 'context_above_512k')):
            with self.subTest(prompt=prompt):
                row = quote_attempt(self.event('minimax-m3', data,
                                               {'prompt_tokens': prompt, 'completion_tokens': 0}), CATALOG)
                self.assertEqual(row['tariff_tier'], tier)
        missing = quote_attempt(self.event('glm-5.3-flash', data, None), CATALOG)
        self.assertEqual(missing['status'], 'missing_usage')
        unknown = quote_attempt(self.event('alias-without-tariff', data, {'prompt_tokens': 12}), CATALOG)
        self.assertEqual(unknown['status'], 'no_text_tariff')
        unpriced_cache = quote_attempt(self.event('glm-5.3-flash', data, {
            'prompt_tokens': 100, 'completion_tokens': 10, 'cache_creation_tokens': 1,
        }), CATALOG)
        self.assertEqual(unpriced_cache['status'], 'missing_component_tariff')

    def test_ledger_bounds_and_unfinished_attempt(self):
        usage = {'prompt_tokens': 100, 'completion_tokens': 100}
        complete = self.event('glm-5.3-flash', '2026-12-13T12:00:00Z', usage)
        outside = dict(complete, request_id='outside', started_at='2026-12-13T13:00:00Z',
                       ended_at='2026-12-13T13:00:01Z')
        pending = dict(complete, event='attempt_started', request_id='unknown', ended_at=None)
        ledger = {'currency': 'CNY', 'provider_key_cumulative_delta_cny': '0.000198', 'checkpoints': [
            {'read_at_utc': '2026-12-13T11:59:00Z', 'checkpoint': 'before', 'used_quota': 10, 'quota_per_cny': 500000},
            {'read_at_utc': '2026-12-13T12:01:00Z', 'checkpoint': 'after', 'used_quota': 109, 'quota_per_cny': 500000},
        ]}
        with TemporaryDirectory() as temp:
            journal = Path(temp) / 'attempts.jsonl'
            journal.write_text(''.join(json.dumps(row) + '\n' for row in [complete, outside, pending]), encoding='utf-8')
            summary = calculate([journal], CATALOG, ledger)
        self.assertEqual(summary['attempt_status_counts'], {'estimated': 2, 'unfinished_attempt': 1})
        self.assertEqual(summary['estimated_cost_cny'], '0.000396')
        comparison = summary['provider_comparison']
        self.assertEqual(comparison['attempts_contained_in_window'], 1)
        self.assertEqual(comparison['unfinished_untimed_or_boundary_attempts'], 1)
        self.assertEqual(comparison['provider_key_cost_basis'], 'exact_key_aggregate')
        self.assertEqual(comparison['provider_minus_tariff_cny'], '0')


if __name__ == '__main__':
    unittest.main()
