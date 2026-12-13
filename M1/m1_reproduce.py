"""Replay frozen M1 journals and regenerate scores, statistics and figures offline."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
from itertools import chain
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
SHARDS = {'main': ('main.a', 'main.b'), 'h3': ('h3.a', 'h3.b')}
REQUIRED = tuple(shard for shards in SHARDS.values() for shard in shards)
OPTIONAL = ('repeat', 'effort')


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_inputs(root):
    manifest_path = root / 'FREEZE_MANIFEST.json'
    expected = (root / 'FREEZE_MANIFEST.sha256').read_text(encoding='utf-8').strip()
    raw_manifest = manifest_path.read_bytes()
    if hashlib.sha256(raw_manifest).hexdigest() != expected:
        raise ValueError('Freeze manifest SHA-256 mismatch')
    manifest = json.loads(raw_manifest)
    verifier = root / 'm1_run.py'
    if verifier.resolve() != verifier or not verifier.is_file() or file_digest(verifier) != manifest['files'].get('m1_run.py'):
        raise ValueError('Frozen file SHA-256 mismatch: m1_run.py')

    from m1_run import RunError, strict_loads, verify_freeze

    first_plan = root / 'plans/main.a.jsonl'
    try:
        protected = verify_freeze(root, first_plan, first_plan.read_bytes(), manifest_path, expected)
    except RunError as error:
        raise ValueError(str(error)) from error
    manifest = strict_loads(raw_manifest)
    needed = {root / f'plans/{block}.jsonl' for block in (*SHARDS, *REQUIRED, *OPTIONAL)}
    needed.update(root / path for path in ('plans/models.json', 'MODEL_PRICES.json',
                                          'm1_data.py', 'm1_score.py', 'm1_stats.py', 'm1_mixed.py', 'm1_cost.py'))
    if not needed <= protected:
        names = ', '.join(str(path.relative_to(root)) for path in sorted(needed - protected))
        raise ValueError(f'Freeze omits a required reproduction input: {names}')
    return expected, manifest


def snapshot_journal(source, destination):
    """Copy an append-only journal through its last complete line at the observed size."""
    remaining = source.stat().st_size
    with source.open('rb') as existing, destination.open('wb') as snapshot:
        while remaining:
            line = existing.readline(remaining)
            if not line or not line.endswith(b'\n'):
                break
            snapshot.write(line)
            remaining -= len(line)


def date(text):
    value = datetime.fromisoformat(text.replace('Z', '+00:00'))
    if value.tzinfo is None:
        raise ValueError('Journal and preregistration timestamps must include their UTC offsets')
    return value


def journal_header(path):
    from m1_run import strict_loads

    with path.open('rb') as stream:
        line = stream.readline()
    return strict_loads(line) if line else None


def block_coverage(root, name):
    from m1_data import jsonl

    plan = root / f'plans/{name}.jsonl'
    source = root / f'runs/{name}.journal.jsonl'
    status = {'plan': str(plan.relative_to(root)), 'journal': str(source.relative_to(root)),
              'scheduled': sum(1 for _ in jsonl(plan)), 'terminal': 0, 'status': 'journal_absent'}
    return plan, source, status


def score_block(root, name, snapshot, manifest, manifest_hash):
    from m1_score import replay

    plan, source, status = block_coverage(root, name)
    header = journal_header(snapshot) if snapshot else None
    if header is None:
        if snapshot:
            status['status'] = 'journal_header_pending'
        return [], status
    if (header.get('event') != 'run_header' or header.get('phase') != 'confirm'
            or header.get('freeze_sha256') != manifest_hash or header.get('input_sha256') != manifest['files'][status['plan']]):
        raise ValueError(f'{source.name} declares a different experiment, freeze or plan')
    if date(header['created_at']) < date(manifest['frozen_at_utc']):
        raise ValueError(f'{source.name} predates the frozen protocol')
    rows = list(replay(plan, snapshot, allow_incomplete=True))
    status.update(status='complete' if len(rows) == status['scheduled'] else 'awaiting_terminal_responses',
                  terminal=len(rows), snapshot_bytes=snapshot.stat().st_size, journal_sha256=file_digest(snapshot),
                  valid=sum(row['verdict'] is not None for row in rows),
                  terminal_by_model=dict(Counter(row['model'] for row in rows)),
                  failures_by_reason=dict(Counter(row['failure_reason'] for row in rows if row['failure_reason'])))
    return rows, status


def join_shards(root, block, shard_rows, manifest):
    from m1_data import jsonl

    indexes = {}
    for shard in SHARDS[block]:
        for row in shard_rows[shard]:
            key = row['request_id']
            if key in indexes:
                raise ValueError(f'Duplicate {block} request across shards: {key}')
            indexes[key] = row
    rows = []
    for request in jsonl(root / f'plans/{block}.jsonl'):
        key = request['request_id']
        row = indexes.pop(key, None)
        if row is None:
            raise ValueError(f'Joined {block} shards lack request {key}')
        rows.append(row)
    if indexes or len(rows) != manifest['request_counts'][block]:
        raise ValueError(f'Joined {block} shards differ from the full frozen plan')
    return rows


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')


def cost_reconciliation(root, snapshots, *, main_only=False):
    from decimal import Decimal

    from m1_cost import calculate
    from m1_run import strict_loads

    pricing = strict_loads((root / 'MODEL_PRICES.json').read_bytes())
    ledger_path = root / 'BUDGET_LEDGER.json'
    ledger_raw = ledger_path.read_bytes()
    ledger = strict_loads(ledger_raw)
    if main_only:
        for index, checkpoint in enumerate(ledger['checkpoints']):
            if checkpoint['checkpoint'] == 'after_main_before_h3':
                first = ledger['checkpoints'][0]
                delta = checkpoint['used_quota'] - first['used_quota']
                ledger['checkpoints'] = ledger['checkpoints'][:index + 1]
                ledger['provider_key_cumulative_delta_cny'] = str(Decimal(delta) / checkpoint['quota_per_cny'])
                break
    endpoint = pricing['sources']['provider_key_model_list']['url'].removesuffix('/models') + '/chat/completions'
    relevant = [source for source, snapshot in snapshots.items()
                if (journal_header(snapshot) or {}).get('endpoint') == endpoint]
    result = calculate([snapshots[path] for path in relevant], pricing, ledger)
    result.pop('attempts')
    result['source_journals'] = [str(path.relative_to(root)) for path in relevant]
    result['ledger_path'] = str(ledger_path.relative_to(root))
    result['ledger_sha256'] = hashlib.sha256(ledger_raw).hexdigest()
    if main_only:
        result['interim'] = True
        result['analysis_scope'] = ('Provider aggregate from the saved ledger, ending at after_main_before_h3 '
                                    'when that checkpoint exists. Journal estimates cover development and main only.')
    return result


def natural_source_sensitivities(rows, primary_stats):
    from m1_stats import _index, _rankings

    paired_evidence = []
    natural_by_source = defaultdict(list)
    for row in rows:
        if row['condition'] == 'NATURAL':
            natural_by_source[row['dataset']].append(row)
        else:
            paired_evidence.append(row)

    sources = sorted(natural_by_source)
    models = primary_stats['configuration_ids']
    resamples = primary_stats['bootstrap_count']
    seed = primary_stats['seed']
    alpha = primary_stats['alpha']
    cluster_field = 'cluster_id'
    same_design = {
        'analysis_role': 'sensitivity_only',
        'configuration_ids': models,
        'bootstrap_count': resamples,
        'seed': seed,
        'alpha': alpha,
        'cluster_field': cluster_field,
        'analysis_scope': 'Only the natural items are restricted. Retain all primary paired ablations.',
    }

    def recompute(included):
        trials = _index(chain(paired_evidence, *(natural_by_source[source] for source in included)))
        result = _rankings(trials, models, resamples, seed, alpha, cluster_field)
        if result['paired_items'] != primary_stats['primary']['paired_items']:
            raise ValueError('Natural source sensitivity altered the primary paired evidence panel')
        return {'included_natural_sources': included,
                'excluded_natural_sources': [source for source in sources if source not in included],
                **result}

    return (
        {**same_design, 'targeted_exclusion': 'healthfc',
         **recompute([source for source in sources if source != 'healthfc'])},
        {**same_design, 'natural_sources': sources,
         'results_by_natural_source': {source: recompute([source]) for source in sources}},
    )


def full_outputs(root, destination, scored, coverage, manifest, *, main_only=False):
    from m1_data import write_jsonl
    from m1_figures import write_figures
    from m1_mixed import fit_mixed
    from m1_run import strict_loads
    from m1_stats import analyze

    main = join_shards(root, 'main', scored, manifest)
    h3 = [] if main_only else join_shards(root, 'h3', scored, manifest)
    repeat, effort = [], None
    if coverage['repeat']['status'] == 'complete':
        repeat = scored['repeat']
    if coverage['effort']['status'] == 'complete':
        effort = scored['effort']
    for block, rows in (('main', main), ('h3', h3), ('repeat', repeat), ('effort', effort)):
        if rows:
            write_jsonl(destination / f'{block}.scored.jsonl', rows)

    models = list(strict_loads((root / 'plans/models.json').read_bytes()))
    stats = analyze([*main, *h3, *repeat], models=models, effort_rows=effort)
    mixed = fit_mixed(main)
    no_healthfc, by_source = natural_source_sensitivities(main, stats)
    outputs = {'confirm.stats.json': stats, 'confirm.mixed.json': mixed,
               'confirm.no_healthfc.json': no_healthfc, 'confirm.by_natural_source.json': by_source}
    for name, result in outputs.items():
        if main_only:
            result['interim'] = True
            result['estimate_status'] = 'provisional_stage_2'
        write_json(destination / name, result)
    figures = write_figures(stats, destination / 'figures')
    return {
        'figures': {name: str(path.relative_to(destination)) if path is not None else None
                    for name, path in figures.items()},
        'natural_source_sensitivity': {'excluding_healthfc': 'confirm.no_healthfc.json',
                                       'single_source': 'confirm.by_natural_source.json'},
    }


def reproduce(root, output, *, allow_partial=False, main_only=False, with_costs=False):
    if allow_partial and main_only:
        raise ValueError('Progress-only and completed Stage 2 modes are mutually exclusive')
    root = root.resolve()
    manifest_hash, manifest = verify_inputs(root)
    if output.exists() or output.is_symlink():
        raise ValueError(f'Choose a new output directory to publish reproduced files: {output}')
    sources = {name: root / f'runs/{name}.journal.jsonl' for name in (*REQUIRED, *OPTIONAL)}
    required_now = SHARDS['main'] if main_only else REQUIRED
    missing = [name for name in required_now if not sources[name].is_file()]
    if missing and not allow_partial:
        raise ValueError(f'Required confirmation journals are missing: {", ".join(missing)}')

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.m1-reproduction-', dir=output.parent) as temporary:
        temporary = Path(temporary)
        stage = temporary / 'outputs'
        stage.mkdir()
        omitted = {path for name, path in sources.items() if main_only and name not in required_now}
        source_files = sorted((root / 'runs').glob('*.journal.jsonl')) if with_costs else sources.values()
        snapshots = {}
        for source in source_files:
            if source not in omitted and source.is_file():
                snapshot = temporary / source.name
                snapshot_journal(source, snapshot)
                snapshots[source] = snapshot

        scored, coverage = {}, {}
        for name, source in sources.items():
            if source in omitted:
                _, _, status = block_coverage(root, name)
                coverage[name] = dict(status, status='omitted_from_stage_2', terminal=None,
                                      journal_present=source.is_file())
                continue
            rows, status = score_block(root, name, snapshots.get(source), manifest, manifest_hash)
            coverage[name] = status
            if not allow_partial and (name in REQUIRED or status['status'] == 'complete'):
                scored[name] = rows
        incomplete = [name for name in required_now if coverage[name]['status'] != 'complete']
        if incomplete and not allow_partial:
            details = ', '.join(f'{name} {coverage[name]["terminal"]}/{coverage[name]["scheduled"]}' for name in incomplete)
            raise ValueError(f'Required confirmation journals are incomplete: {details}')
        for block in OPTIONAL:
            if coverage[block]['scheduled'] != manifest['request_counts'][block]:
                raise ValueError(f'{block} scheduled count differs from the freeze')

        report = {
            'mode': 'progress_only' if allow_partial else 'confirmatory_replay',
            'replayed_at_utc': datetime.now(timezone.utc).isoformat(),
            'freeze_sha256': manifest_hash,
            'frozen_at_utc': manifest['frozen_at_utc'],
            'verified_frozen_files': len(manifest['files']),
            'blocks': coverage,
            'figures': None,
        }
        if main_only:
            report.update(mode='completed_main_stage_2', interim=True, estimate_status='provisional_stage_2',
                          missing_blocks=[name for name in sources if sources[name] in omitted],
                          holm_scope=('Use the frozen five-test family. H3 family members are unestimable '
                                      'in this replay, so stage-2 inference is provisional.'))
        if not allow_partial:
            report.update(full_outputs(root, stage, scored, coverage, manifest, main_only=main_only))
        if with_costs:
            name = 'progress.costs.json' if allow_partial else 'confirm.costs.json'
            write_json(stage / name, cost_reconciliation(root, snapshots, main_only=main_only))
            report['pricing_reconciliation'] = name
        name = 'progress.json' if allow_partial else 'reproduction_status.json'
        write_json(stage / name, report)
        stage.rename(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, help='new destination directory for reproduced outputs')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--allow-partial', action='store_true', help='write coverage only, without confirmatory estimates')
    mode.add_argument('--main-only', action='store_true', help='replay both completed main shards for provisional Stage 2 estimates')
    parser.add_argument('--with-costs', action='store_true', help='reconcile prices against the existing provider key ledger')
    args = parser.parse_args(argv)
    default_name = 'main_stage2' if args.main_only else 'reproduced-progress' if args.allow_partial else 'reproduced'
    default = ROOT / default_name
    output = args.output_dir or default
    try:
        report = reproduce(ROOT, output, allow_partial=args.allow_partial, main_only=args.main_only,
                           with_costs=args.with_costs)
    except (ImportError, OSError, TypeError, ValueError, KeyError) as error:
        parser.exit(1, f'm1_reproduce: {error}\n')
    for name, status in report['blocks'].items():
        terminal = status['terminal']
        counts = f' {terminal}/{status["scheduled"]}' if terminal is not None else ''
        print(f'{name}{counts} ({status["status"]})')
    print(output)
    return 0


if __name__ == '__main__':
    sys.exit(main())
