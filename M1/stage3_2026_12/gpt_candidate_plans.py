"""Build and verify model-neutral Task B plans entirely from first-round files."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PLAN_DIR = 'GPT_PLAN_CANDIDATES'
MANIFEST = 'GPT_CANDIDATE_FREEZE.json'
MANIFEST_CHECKSUM = 'GPT_CANDIDATE_FREEZE.sha256'
SEED = 541882914
BOOTSTRAP_SEED = 541882915
ROOT_INPUTS = (
    'PREREG.md', 'm1_design.py', 'm1_score.py', 'm1_stats.py', 'DATA_MANIFEST.json',
    'plans/main.jsonl', 'plans/h3.jsonl', 'data/materials/ablation_dev.jsonl',
    'data/materials/natural_dev.jsonl', 'data/materials/ablation_confirm.jsonl',
)
PRIMARY = 'glm-5.4'
DEVELOPMENT = 'glm-5.3-flash'
NEI = 'NOT_ENOUGH_INFO'
BASE = 'base'
DIRECTIONS = {'SUPPORTS', 'REFUTES'}
DEFINITION_VARIANTS = ('strict', 'loose', 'paraphrase_a', 'paraphrase_b')
SOURCE_KEYS = {'request_id', 'model', 'params', 'block'}
EXPECTED_PLAN_COUNTS = {'pilot': 15, 'minimum': 3400, 'standard': 4150, 'full': 6650}


def digest(value):
    return sha256(value).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def order(namespace, *keys):
    return digest(encode([SEED, namespace, *keys]))


def role_text(row):
    system, user = row['messages']
    prefix = f'Item {row["position"]:08d}\n\n'
    if system['role'] != 'system' or user['role'] != 'user' or not user['content'].startswith(prefix):
        raise ValueError(f'Unexpected message structure in {row["request_id"]}')
    return system['content'], user['content'][len(prefix):]


def cell_key(row):
    return row['item_id'], row['condition'], row['prompt_variant']


def read_panel(path, expected_hash, reference_model, expected_rows, expected_models):
    source_hash = sha256()
    cells = {}
    seen_ids = set()
    models = set()
    model_coverage = defaultdict(set)
    with path.open('rb') as source:
        for line in source:
            source_hash.update(line)
            row = json.loads(line)
            request_id, model = row['request_id'], row['model']
            if request_id in seen_ids or row['repeat'] != 0:
                raise ValueError(f'Duplicate or repeated first-round request: {request_id}')
            seen_ids.add(request_id)
            models.add(model)
            key = cell_key(row)
            if model in model_coverage[key]:
                raise ValueError(f'Duplicate first-round cell for {model}: {key}')
            model_coverage[key].add(model)
            if key in cells:
                compare = cells[key]
                fields = ('dataset', 'cluster_id', 'source_record', 'source_page', 'gold', 'original_gold')
                if role_text(row) != role_text(compare) or any(row[name] != compare[name] for name in fields):
                    raise ValueError(f'Models saw different text or labels for {key}')
            if key not in cells or model == reference_model:
                cells[key] = row
    if (expected_hash is not None and source_hash.hexdigest() != expected_hash) or (
        len(seen_ids) != expected_rows or len(models) != expected_models or reference_model not in models
    ):
        raise ValueError(f'First-round plan failed provenance check: {path.name}')
    common = {key: row for key, row in cells.items() if model_coverage[key] == models}
    if any(row['model'] != reference_model for row in common.values()):
        raise ValueError(f'Deterministic first-round reference is missing: {path.name}')
    return common, source_hash.hexdigest()


def read_jsonl(path):
    with path.open('rb') as data:
        return [json.loads(line) for line in data]


def validate_pilot_development_inputs(pilot, project):
    materials = {row['item_id']: row for row in read_jsonl(project / 'data/materials/ablation_dev.jsonl')}
    for row in pilot:
        material = materials[row['item_id']]
        condition = row['condition']
        expected_evidence = material['full'] if condition == 'FULL' else material['omit']
        body = f'Claim:\n{material["claim"]}'
        if condition != 'CLAIM-ONLY':
            body += f'\n\nEvidence:\n{expected_evidence}'
        gold = material['original_gold'] if condition in ('CLAIM-ONLY', 'FULL') else material['omit_gold']
        fields = ('dataset', 'cluster_id', 'source_record', 'source_page', 'original_gold')
        if role_text(row)[1] != body or row['gold'] != gold or any(row[key] != material[key] for key in fields):
            raise ValueError(f'Pilot text or label differs from frozen development material: {row["item_id"]}')


def index_omissions(panel):
    omissions = {}
    for row in panel.values():
        condition = row['condition']
        if condition not in ('OMIT-NEI', 'OMIT-EI'):
            continue
        item = row['item_id']
        if row['prompt_variant'] != BASE or item in omissions or row['original_gold'] not in DIRECTIONS or (
            condition == 'OMIT-NEI' and row['gold'] != NEI
        ) or (condition == 'OMIT-EI' and row['gold'] != row['original_gold']):
            raise ValueError(f'Unexpected omission condition: {item}')
        omissions[item] = row
    return omissions


def base_cells(omissions, panel):
    for row in omissions:
        for condition in ('FULL', row['condition'], 'CLAIM-ONLY'):
            pair = panel[row['item_id'], condition, BASE]
            if pair['cluster_id'] != row['cluster_id'] or pair['original_gold'] != row['original_gold']:
                raise ValueError(f'Inconsistent base pair: {row["item_id"]}')
            yield pair


def make_pilot(dev, main, project):
    omissions = index_omissions(dev)
    # One insufficient item from each source and two still-sufficient items.
    strata = (
        ('sufficient_facts_fever', 'OMIT-NEI', 'REFUTES'),
        ('sufficient_facts_hover', 'OMIT-NEI', 'SUPPORTS'),
        ('sufficient_facts_vitaminc', 'OMIT-NEI', 'SUPPORTS'),
        ('sufficient_facts_fever', 'OMIT-EI', 'SUPPORTS'),
        ('sufficient_facts_vitaminc', 'OMIT-EI', 'REFUTES'),
    )
    confirm_clusters = {row['cluster_id'] for row in main.values()}
    chosen_clusters = set()
    chosen = []
    for dataset, condition, direction in strata:
        pool = [row for row in omissions.values() if (row['dataset'], row['condition'], row['original_gold']) == (
            dataset, condition, direction
        ) and row['cluster_id'] not in confirm_clusters | chosen_clusters]
        if not pool:
            raise ValueError(f'No eligible development item in {dataset}/{condition}/{direction}')
        row = min(pool, key=lambda item: order('pilot-sampling', item['item_id']))
        chosen.append(row)
        chosen_clusters.add(row['cluster_id'])
    pilot = list(base_cells(chosen, dev))
    validate_pilot_development_inputs(pilot, project)
    return pilot


def select_candidates(main, h3, dev, project):
    omissions = index_omissions(main)
    if Counter(row['condition'] for row in omissions.values()) != {'OMIT-NEI': 650, 'OMIT-EI': 200}:
        raise ValueError('Unexpected composition for the first-round common high-model cohort')
    h3_items = {item for item, _, _ in h3}
    if len(h3_items) != 400 or len({omissions[item]['cluster_id'] for item in h3_items}) != 400 or any(
        omissions[item]['condition'] != 'OMIT-NEI' for item in h3_items
    ) or len(h3) != len(h3_items) * 8:
        raise ValueError('H3 did not share 400 distinct insufficient items with the main cohort')
    if any(not (condition in ('FULL', 'OMIT-NEI') and variant in DEFINITION_VARIANTS)
           for (_, condition, variant) in h3):
        raise ValueError('Unexpected H3 conditions or variants')
    for (item, condition, _), row in h3.items():
        base = main[item, condition, BASE]
        if role_text(row)[1] != role_text(base)[1] or any(row[field] != base[field] for field in (
            'gold', 'original_gold', 'source_record', 'dataset', 'cluster_id', 'source_page'
        )):
            raise ValueError(f'H3 text or metadata differs from its base item: {item}/{condition}')

    minimum_items = [row for item, row in omissions.items() if item in h3_items or row['condition'] == 'OMIT-EI']
    strict_loose = [row for (_, _, variant), row in h3.items() if variant in ('strict', 'loose')]
    paraphrases = [row for (_, _, variant), row in h3.items() if variant in ('paraphrase_a', 'paraphrase_b')]
    natural = [row for row in main.values() if row['condition'] == 'NATURAL']
    minimum = list(base_cells(minimum_items, main)) + strict_loose
    standard = list(base_cells(omissions.values(), main)) + strict_loose
    return {'pilot': make_pilot(dev, main, project), 'minimum': minimum, 'standard': standard,
            'full': standard + paraphrases + natural}


def encode_plan(tier, sources):
    ordered = sorted(sources, key=lambda row: order('dispatch', *cell_key(row)))
    if len(ordered) != len({cell_key(row) for row in ordered}) or len(ordered) != EXPECTED_PLAN_COUNTS[tier]:
        raise ValueError(f'Unexpected count or duplicate cell in {tier}')
    rows = []
    for index, source in enumerate(ordered, 1):
        row = {key: value for key, value in source.items() if key not in SOURCE_KEYS}
        rows.append({
            **row, 'request_id': f'gpt3-{tier}-{index:05d}', 'dispatch_index': index,
            'params': {}, 'block': f'gpt_stage3_{tier}',
            'source_request_id': source['request_id'], 'source_model': source['model'], 'source_block': source['block'],
        })
    return b''.join(encode(row) + b'\n' for row in rows)


def source_hashes(project):
    manifest_bytes = (project / 'FREEZE_MANIFEST.json').read_bytes()
    manifest_hash = digest(manifest_bytes)
    if manifest_hash != (project / 'FREEZE_MANIFEST.sha256').read_text(encoding='utf-8').strip():
        raise ValueError('Original freeze manifest checksum does not match')
    original = json.loads(manifest_bytes)['files']
    hashes = {name: digest((project / name).read_bytes()) for name in ROOT_INPUTS}
    if any(hashes[name] != original[name] for name in ROOT_INPUTS):
        raise ValueError('At least one checked original frozen artifact differs from its checksum')
    for name in ('followup_2026_12_14/H2_RESULTS.md', 'm1_h2_followup.py'):
        hashes[name] = digest((project / name).read_bytes())
    return manifest_hash, hashes


def write_only_if_new(path, payload, verify):
    if path.exists() or verify:
        if path.read_bytes() != payload:
            raise ValueError(f'Existing artifact would differ: {path.name}')
        return
    with path.open('xb') as stream:
        stream.write(payload)


def build(project, stage_dir, verify):
    original_hash, sources = source_hashes(project)
    main, _ = read_panel(project / 'plans/main.jsonl', sources['plans/main.jsonl'], PRIMARY, 51192, 8)
    h3, _ = read_panel(project / 'plans/h3.jsonl', sources['plans/h3.jsonl'], PRIMARY, 25600, 8)
    dev, dev_hash = read_panel(project / 'plans/dev.jsonl', None, DEVELOPMENT, 1674, 3)
    sources['plans/dev.jsonl'] = dev_hash
    candidates = select_candidates(main, h3, dev, project)
    fixed = {name: (stage_dir / name).read_bytes() for name in ('PREREG_GPT.md', 'gpt_candidate_plans.py')}
    plans = {}
    for tier, rows in candidates.items():
        name = f'{PLAN_DIR}/{tier}.jsonl'
        fixed[name] = encode_plan(tier, rows)
        plans[tier] = {
            'path': name, 'rows_per_model': len(rows), 'planned_models': 2, 'total_rows_at_two_models': 2 * len(rows),
            'counts_by_variant_and_condition': dict(Counter(
                f'{row["prompt_variant"]}/{row["condition"]}' for row in rows
            )),
            'distinct_instances': len({row['item_id'] for row in rows}),
            'distinct_claim_clusters': len({row['cluster_id'] for row in rows}),
        }
    manifest_path = stage_dir / MANIFEST
    frozen_at = (json.loads(manifest_path.read_bytes())['frozen_at_utc'] if manifest_path.exists() else
                 datetime.now(timezone.utc).isoformat(timespec='seconds'))
    manifest = {
        'schema_version': 1, 'status': 'offline_candidate_freeze_no_deployment', 'frozen_at_utc': frozen_at,
        'selection_seed': SEED, 'bootstrap_seed': BOOTSTRAP_SEED,
        'source_freeze_manifest_sha256': original_hash, 'source_files_m1_relative': sources,
        'source_models': {'main': PRIMARY, 'h3': PRIMARY, 'dev': DEVELOPMENT},
        'candidate_models_not_authorized': {'light': 'gpt-6-luna', 'flagship': 'gpt-6.1-sol',
                                            'possible_flagship_replacement': 'gpt-6.2-sol'},
        'plans': plans, 'files': {name: digest(content) for name, content in fixed.items()},
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2).encode('utf-8') + b'\n'
    if not verify:
        (stage_dir / PLAN_DIR).mkdir(exist_ok=True)
    for name, content in fixed.items():
        write_only_if_new(stage_dir / name, content, verify)
    write_only_if_new(manifest_path, manifest_bytes, verify)
    write_only_if_new(stage_dir / MANIFEST_CHECKSUM, (digest(manifest_bytes) + '\n').encode('ascii'), verify)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='rebuild in memory and compare files without writing')
    options = parser.parse_args()
    manifest = build(HERE.parent, HERE, options.verify)
    print(json.dumps({'status': manifest['status'],
                      'counts_per_model': {tier: plan['rows_per_model'] for tier, plan in manifest['plans'].items()},
                      'manifest_sha256': digest((HERE / MANIFEST).read_bytes())}, ensure_ascii=False))


if __name__ == '__main__':
    main()
