"""Replay unchanged response journals into one score per planned request."""

import argparse
from collections import Counter
from pathlib import Path

from m1_data import LABELS, jsonl, write_jsonl
from m1_run import sha256, strict_loads


META = ('request_id', 'model', 'item_id', 'cluster_id', 'source_page', 'dataset', 'condition',
        'prompt_variant', 'gold', 'original_gold', 'repeat', 'block', 'source_record')


def output_verdict(attempt):
    if attempt['outcome'] != 'success':
        return None, attempt['outcome']
    try:
        response = strict_loads(attempt['response_text'])
        choices = response['choices']
        if len(choices) != 1:
            return None, 'choice_count'
        choice = choices[0]
        if choice.get('finish_reason') in ('length', 'content_filter', 'tool_calls', 'function_call'):
            return None, f'finish_{choice["finish_reason"]}'
        parsed = strict_loads(choice['message']['content'])
        if isinstance(parsed, dict) and parsed.keys() == {'verdict'} and parsed['verdict'] in LABELS:
            return parsed['verdict'], None
    except (KeyError, TypeError, ValueError, UnicodeError, IndexError, RecursionError):
        return None, 'invalid_json_output'
    return None, 'invalid_verdict_schema'


def replay(plan_file, journal_file, *, allow_incomplete=False):
    events = iter(jsonl(journal_file))
    header = next(events)
    if header['event'] != 'run_header' or header['input_sha256'] != sha256(plan_file.read_bytes()):
        raise ValueError('Journal and plan SHA-256 do not match')
    terminal = {}
    for event in events:
        if event['event'] == 'attempt_finished' and event['terminal']:
            key = event['request_id']
            if key in terminal:
                raise ValueError(f'Multiple terminal responses for {key}')
            terminal[key] = event
    for request in jsonl(plan_file):
        key = request['request_id']
        attempt = terminal.pop(key, None)
        if attempt is None:
            if allow_incomplete:
                continue
            raise ValueError(f'Missing terminal response for {key}')
        if request['model'] != attempt['requested_model']:
            raise ValueError(f'Model mismatch for {key}')
        verdict, reason = output_verdict(attempt)
        yield {
            **{field: request[field] for field in META},
            'verdict': verdict,
            'failure_reason': reason,
            'returned_model': attempt['returned_model'],
            'latency_ms': attempt.get('latency_ms'),
            'usage': attempt['usage'],
        }
    if terminal:
        raise ValueError('Journal contains requests outside its declared plan')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--journal', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-incomplete', action='store_true', help='development or progress reporting only')
    args = parser.parse_args()
    rows = list(replay(args.plan, args.journal, allow_incomplete=args.allow_incomplete))
    write_jsonl(args.output, rows)
    print(f'Scored {len(rows)} requests with failure counts {dict(Counter(row["failure_reason"] for row in rows if row["failure_reason"]))}')


if __name__ == '__main__':
    main()
