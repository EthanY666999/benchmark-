"""Read the provider's key-scoped ledger and summarize M1 usage without model calls."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import json
import os
from pathlib import Path
from urllib.request import build_opener, HTTPRedirectHandler, Request

from m1_data import jsonl
from m1_run import utc_now


BASE_URL = 'https://token.ai-galaxy.com'


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def provider_get(path, key=None):
    headers = {'Accept': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    with build_opener(NoRedirect()).open(Request(BASE_URL + path, headers=headers), timeout=20) as response:
        body = response.read().decode('utf-8')
    if key and key in body:
        raise ValueError('Provider unexpectedly echoed the credential')
    return json.loads(body)


def read_spend(checkpoint):
    key = os.environ.get('ZHIXINGYUN_API_KEY')
    if not key:
        raise ValueError('Set ZHIXINGYUN_API_KEY in the environment')
    status = provider_get('/api/status')['data']
    quota = provider_get('/api/usage/token/', key)['data']
    if status['quota_display_type'] != 'CNY' or Decimal(str(status['usd_exchange_rate'])) != 1:
        raise ValueError('Reverify the provider quota conversion before continuing')
    factor = int(status['quota_per_unit'])
    if factor <= 0 or quota['object'] != 'token_usage':
        raise ValueError('Cannot identify provider ledger units')
    return {
        'read_at_utc': utc_now(),
        'checkpoint': checkpoint,
        'quota_per_cny': factor,
        'used_quota': int(quota['total_used']),
        'available_quota': int(quota['total_available']),
        'balance_cny': str(Decimal(quota['total_available']) / factor),
    }


def journal_usage(files):
    models = defaultdict(Counter)
    for path in files:
        for event in jsonl(path):
            if event['event'] != 'attempt_finished':
                continue
            usage = event['usage'] or {}
            counts = models[event['requested_model']]
            counts['attempts'] += 1
            counts['terminal'] += int(event['terminal'])
            counts['reported_usage'] += int(bool(usage))
            counts['unreported_usage'] += int(not usage)
            counts['prompt_tokens'] += usage.get('prompt_tokens') or 0
            counts['completion_tokens'] += usage.get('completion_tokens') or 0
            detail_output = usage.get('completion_tokens_details') or {}
            detail_input = usage.get('prompt_tokens_details') or {}
            reasoning = detail_output.get('reasoning_tokens')
            cached = detail_input.get('cached_tokens', usage.get('prompt_cache_hit_tokens'))
            if reasoning is not None:
                counts['reasoning_tokens'] += reasoning
                counts['reported_reasoning_tokens'] += 1
            if cached is not None:
                counts['cached_prompt_tokens'] += cached
                counts['reported_cached_tokens'] += 1
    return {name: dict(counts) for name, counts in sorted(models.items())}


def update_ledger(destination, new_snapshot, journals):
    old = json.loads(destination.read_text()) if destination.exists() else {}
    checkpoints = old.get('checkpoints', []) + [new_snapshot]
    initial = checkpoints[0]
    if initial['quota_per_cny'] != new_snapshot['quota_per_cny']:
        raise ValueError('Provider quota conversion changed during the experiment')
    used = new_snapshot['used_quota'] - initial['used_quota']
    if used < 0:
        raise ValueError('Provider total usage moved backwards during the experiment')
    result = {
        'currency': 'CNY',
        'authorized_budget_upper_cny': 5000,
        'basis': 'Actual key-wide provider quota delta divided by quota_per_cny. Shared use of the same key may contribute. Individual charges are only asserted if separately reconciled.',
        'provider_key_cumulative_delta_cny': str(Decimal(used) / new_snapshot['quota_per_cny']),
        'provider_balance_cny': new_snapshot['balance_cny'],
        'checkpoints': checkpoints,
        'local_attempt_usage_per_model': journal_usage(journals),
    }
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(destination)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint')
    parser.add_argument('--ledger', type=Path, default=Path('BUDGET_LEDGER.json'))
    parser.add_argument('--journals', nargs='*', type=Path, default=[])
    args = parser.parse_args()
    result = update_ledger(args.ledger, read_spend(args.checkpoint), args.journals)
    print('provider_key_cumulative_delta_cny', result['provider_key_cumulative_delta_cny'])
    print('provider_balance_cny', result['provider_balance_cny'])


if __name__ == '__main__':
    main()
