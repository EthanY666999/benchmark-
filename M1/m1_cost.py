"""Estimate individual M1 chat attempts and compare with the provider's key ledger."""

import argparse
from collections import Counter
from datetime import datetime, time, timezone
from decimal import Decimal
import json
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parent
MILLION = Decimal(1_000_000)


def timestamp(text):
    if not isinstance(text, str):
        raise ValueError('Expected a timestamp string')
    value = datetime.fromisoformat(text.replace('Z', '+00:00'))
    if value.tzinfo is None:
        raise ValueError('Expected a timestamp with a UTC offset')
    return value.astimezone(timezone.utc)


def amount(value):
    return format(value.normalize(), 'f')


def token_count(*values):
    for value in values:
        if value is not None:
            if type(value) is not int or value < 0:
                raise ValueError('Token counts must be nonnegative integers')
            return value
    return None


def usage_tokens(usage):
    inputs = usage.get('prompt_tokens_details') or usage.get('input_tokens_details') or {}
    outputs = usage.get('completion_tokens_details') or usage.get('output_tokens_details') or {}
    if not isinstance(inputs, dict) or not isinstance(outputs, dict):
        raise ValueError('Token details must be JSON objects')
    prompt = token_count(usage.get('prompt_tokens'), usage.get('input_tokens'))
    completion = token_count(usage.get('completion_tokens'), usage.get('output_tokens'))
    return {
        'prompt': prompt,
        'completion': completion,
        'reasoning': token_count(outputs.get('reasoning_tokens'), usage.get('reasoning_tokens')),
        'cache_read': token_count(inputs.get('cached_tokens'), usage.get('prompt_cache_hit_tokens'),
                                  usage.get('cache_read_input_tokens')),
        'cache_write': token_count(inputs.get('cache_creation_tokens'), inputs.get('cache_write_tokens'),
                                   usage.get('cache_creation_tokens'), usage.get('cache_creation_input_tokens')),
        'cache_write_5m': token_count(inputs.get('cache_creation_tokens_5m'), usage.get('cache_creation_tokens_5m')),
        'cache_write_1h': token_count(inputs.get('cache_creation_tokens_1h'), usage.get('cache_creation_tokens_1h')),
        'cache_write_12h': token_count(inputs.get('cache_creation_tokens_12h'), usage.get('cache_creation_tokens_12h')),
    }


def billed_components(tokens):
    """A chat prompt token appears in one input bucket. Reasoning is part of output."""
    read = tokens['cache_read'] or 0
    short_write = tokens['cache_write_5m'] or 0
    hour_write = tokens['cache_write_1h'] or 0
    long_write = tokens['cache_write_12h'] or 0
    write = tokens['cache_write']
    if write is None:
        write = short_write + hour_write + long_write
    if short_write + hour_write + long_write > write or read + write > tokens['prompt']:
        raise ValueError('Cache counts do not fit the reported chat prompt count')
    if tokens['reasoning'] is not None and tokens['reasoning'] > tokens['completion']:
        raise ValueError('Reasoning exceeds the reported chat completion count')
    return {
        'input': tokens['prompt'] - read - write,
        'output': tokens['completion'],
        'cache_read': read,
        'cache_write': write - hour_write - long_write,
        'cache_write_1h': hour_write,
        'cache_write_12h': long_write,
    }


def tariff_tier(model, catalog, prompt_tokens, instant):
    schedule = model['schedule']
    if schedule == 'shanghai_weekly_peak':
        rule = catalog['shanghai_peak']
        local = instant.astimezone(ZoneInfo(rule['timezone']))
        local_time = local.time()
        peak = local.isoweekday() in rule['weekdays_iso'] and any(
            time.fromisoformat(start) <= local_time < time.fromisoformat(end)
            for start, end in rule['windows_local_left_closed']
        )
        name = 'peak' if peak else rule['otherwise']
    elif schedule == 'context_512000_tokens':
        limit = catalog['context_512000_tokens']['first_tier_max_prompt_tokens_inclusive']
        name = 'context_up_to_512k' if prompt_tokens <= limit else 'context_above_512k'
    elif schedule == 'flat':
        name = 'base'
    else:
        raise ValueError(f'Unknown pricing schedule {schedule!r}')
    return next(tier for tier in model['tiers'] if tier['id'] == name)


def quote_attempt(event, catalog):
    """Return the current tariff estimate for one event, retaining unknown charges."""
    model_id = event['requested_model']
    headers = event.get('http_headers') or {}
    row = {
        'request_id': event['request_id'],
        'provider_request_id': headers.get('x-request-id'),
        'attempt': event['attempt'],
        'phase': event.get('phase'),
        'requested_model': model_id,
        'returned_model': event.get('returned_model'),
        'http_status': event.get('http_status'),
        'outcome': event.get('outcome'),
        'started_at': event.get('started_at'),
        'ended_at': event.get('ended_at'),
        'usage_tokens': None,
        'tariff_tier': None,
        'estimated_cost_cny': None,
        'cost_basis': 'unknown',
    }
    if event['event'] == 'attempt_started':
        return dict(row, status='unfinished_attempt')

    model = catalog['models'].get(model_id)
    usage = event.get('usage')
    if isinstance(usage, dict) and usage:
        try:
            row['usage_tokens'] = usage_tokens(usage)
        except ValueError as error:
            return dict(row, status='invalid_usage', detail=str(error))
    if model is None or model['pricing_kind'] != 'text_tokens':
        return dict(row, status='no_text_tariff')
    tokens = row['usage_tokens']
    if not tokens or tokens['prompt'] is None or tokens['completion'] is None:
        return dict(row, status='missing_usage')
    if not row['started_at']:
        return dict(row, status='missing_request_timestamp')

    try:
        components = billed_components(tokens)
        start = timestamp(row['started_at'])
        end = timestamp(row['ended_at']) if row['ended_at'] else start
    except ValueError as error:
        return dict(row, status='invalid_usage_or_time', detail=str(error))

    tier = tariff_tier(model, catalog, tokens['prompt'], start)
    rates = tier['rates_cny_per_million']
    row['tariff_tier'] = tier['id']
    row['changes_tariff_while_running'] = tier['id'] != tariff_tier(model, catalog, tokens['prompt'], end)['id']
    missing_rates = [name for name, count in components.items() if count > 0 and name not in rates]
    if missing_rates:
        return dict(row, status='missing_component_tariff', missing_component_rates=missing_rates)

    quoted = sum((Decimal(rates[name]) * count for name, count in components.items() if count), Decimal(0)) / MILLION
    return dict(row, status='estimated', cost_basis='public_tariff_estimate',
                billed_token_estimate=components, estimated_cost_cny=amount(quoted))


def journal_attempts(paths):
    for path in dict.fromkeys(path.resolve() for path in paths):
        pending = {}
        with path.open(encoding='utf-8') as source:
            for number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f'{path}:{number}: unable to read journal row: {error}') from error
                event = row.get('event')
                if event == 'attempt_started':
                    pending[row['request_id'], row['attempt']] = row
                elif event == 'attempt_finished':
                    pending.pop((row['request_id'], row['attempt']), None)
                    yield path, row
        for row in pending.values():
            yield path, row


def estimate_total(rows):
    return sum((Decimal(row['estimated_cost_cny']) for row in rows
                if row['estimated_cost_cny'] is not None), Decimal(0))


def compare_ledger(rows, ledger):
    checkpoints = ledger['checkpoints']
    if len(checkpoints) < 2:
        return {'status': 'need_two_provider_checkpoints'}
    first, last = checkpoints[0], checkpoints[-1]
    since = timestamp(first['read_at_utc'])
    until = timestamp(last['read_at_utc'])
    scale = first['quota_per_cny']
    if ledger['currency'] != 'CNY' or scale <= 0 or scale != last['quota_per_cny'] or since > until:
        raise ValueError('Provider checkpoints do not have comparable time and CNY units')
    actual = Decimal(last['used_quota'] - first['used_quota']) / scale
    if actual < 0 or actual != Decimal(ledger['provider_key_cumulative_delta_cny']):
        raise ValueError('Provider ledger total does not match its endpoint checkpoints')

    in_window = []
    other_window_rows = 0
    for row in rows:
        try:
            began = timestamp(row['started_at']) if row['started_at'] else None
            ended = timestamp(row['ended_at']) if row['ended_at'] else None
        except ValueError:
            other_window_rows += 1
            continue
        if began is not None and ended is not None and since <= began <= ended <= until:
            in_window.append(row)
        elif (began is None or began <= until) and (ended is None or ended >= since):
            other_window_rows += 1

    subtotal = estimate_total(in_window)
    return {
        'status': 'compared',
        'first_checkpoint': first['checkpoint'],
        'last_checkpoint': last['checkpoint'],
        'window_start_utc': since.isoformat(),
        'window_end_utc': until.isoformat(),
        'provider_key_cost_basis': 'exact_key_aggregate',
        'provider_key_cumulative_delta_cny': amount(actual),
        'attempts_contained_in_window': len(in_window),
        'unfinished_untimed_or_boundary_attempts': other_window_rows,
        'attempts_in_window_without_estimate': sum(row['estimated_cost_cny'] is None for row in in_window),
        'tariff_estimate_in_window_cny': amount(subtotal),
        'provider_minus_tariff_cny': amount(actual - subtotal),
        'provider_quota_per_cny': scale,
    }


def calculate(paths, catalog, ledger=None):
    if catalog['currency'] != 'CNY':
        raise ValueError('Expected CNY public tariffs')
    rows = [dict(quote_attempt(event, catalog), journal=str(path)) for path, event in journal_attempts(paths)]
    result = {
        'currency': 'CNY',
        'pricing_version': catalog['pricing_version'],
        'tariff_observed_utc': catalog['public_market_read_at_utc'],
        'attempt_count': len(rows),
        'attempt_status_counts': dict(Counter(row['status'] for row in rows)),
        'estimated_cost_cny': amount(estimate_total(rows)),
        'attempts_missing_cache_read_count': sum(row['status'] == 'estimated' and row['usage_tokens']['cache_read'] is None
                                                 for row in rows),
        'estimate_basis': 'Observed public rates; use attempt start for time tiers, subtract reported cache from prompt, '
                          'treat unreported cache as zero, and count reasoning inside completion.',
        'provider_comparison': compare_ledger(rows, ledger) if ledger else None,
        'attempts': rows,
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journals', type=Path, nargs='+')
    parser.add_argument('--prices', type=Path, default=ROOT / 'MODEL_PRICES.json')
    parser.add_argument('--ledger', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    prices = json.loads(args.prices.read_text(encoding='utf-8'))
    ledger = json.loads(args.ledger.read_text(encoding='utf-8')) if args.ledger else None
    result = calculate(args.journals, prices, ledger)
    if args.summary_only:
        del result['attempts']
    output = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(output + '\n', encoding='utf-8')
    else:
        print(output)


if __name__ == '__main__':
    main()
