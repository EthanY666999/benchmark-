"""Build the M1 materials from revision-pinned author releases."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import random
import re
import unicodedata


LABELS = ('SUPPORTS', 'REFUTES', 'NOT_ENOUGH_INFO')
SUPPORTS, REFUTES, NEI = LABELS
RAW = Path('data/raw')
SEED = 1182071
RED = re.compile(r'<span style="color:red;">(.*?)</span>', re.DOTALL)
PAGE = re.compile(r'\[\[(.*?)\]\]')


def jsonl(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def write_jsonl(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def claim_key(claim):
    text = ' '.join(unicodedata.normalize('NFKC', claim).casefold().split())
    return hashlib.sha256(text.encode()).hexdigest()


def record(dataset, source_record, claim, source_page):
    return {
        'dataset': dataset,
        'source_record': source_record,
        'item_id': hashlib.sha256(f'{dataset}:{source_record}'.encode()).hexdigest(),
        'claim': claim,
        'cluster_id': claim_key(claim),
        'source_page': source_page or None,
    }


def ablated_rows():
    for corpus in ('fever', 'hover', 'vitaminc'):
        path = RAW / 'sufficient_facts' / f'{corpus}_sufficient_facts.jsonl'
        for line, row in enumerate(jsonl(path), 1):
            original = row['text_orig']
            if RED.findall(original) != row['removed']:
                raise ValueError(f'Inconsistent omission markup on {path}:{line}')
            full = RED.sub(r'\1', original)
            omit = RED.sub('', original)
            reference = ''.join(f'[[{page}]]{sentence}' for page, sentence in row['evidence'])
            if re.sub(r'\s', '', omit) != re.sub(r'\s', '', reference):
                raise ValueError(f'Published post-omission characters differ on {path}:{line}')
            if row['label_after'] not in ('NOT ENOUGH', 'ENOUGH -- IRRELEVANT', 'ENOUGH -- REPEATED'):
                raise ValueError(f'Unknown human label on {path}:{line}')
            direction = {'SUPPORTS': SUPPORTS, 'SUPPORTED': SUPPORTS, 'REFUTES': REFUTES}[row['label_before']]
            pages = PAGE.findall(full)
            yield {
                **record(f'sufficient_facts_{corpus}', line, row['claim'], pages[0] if pages else None),
                'full': full,
                'omit': omit,
                'original_gold': direction,
                'omit_gold': NEI if row['label_after'] == 'NOT ENOUGH' else direction,
                'published_omit_label': row['label_after'],
                'omission_type': row['type'],
            }


def vitaminc_rows():
    for row in jsonl(RAW / 'vitaminc' / 'test.jsonl'):
        if row['revision_type'] != 'real' or not row['evidence'].strip():
            continue
        yield {
            **record('vitaminc', row['unique_id'], row['claim'], row['page']),
            'evidence': row['evidence'],
            'gold': NEI if row['label'] == 'NOT ENOUGH INFO' else row['label'],
        }


def averitec_rows():
    label_map = {'Supported': SUPPORTS, 'Refuted': REFUTES, 'Not Enough Evidence': NEI}
    for split in ('train', 'dev'):
        with (RAW / 'averitec' / f'{split}.json').open(encoding='utf-8') as stream:
            rows = json.load(stream)
        for index, row in enumerate(rows):
            if row['label'] not in label_map:
                continue
            parts = []
            urls = []
            omitted_placeholders = 0
            for question in row['questions']:
                answers = []
                for answer in question['answers']:
                    if answer['answer_type'] == 'Unanswerable':
                        omitted_placeholders += 1
                        continue
                    url = answer.get('source_url')
                    if not url or not answer['answer'].strip():
                        continue
                    urls.append(url)
                    answers.append(answer['answer'])
                    if answer.get('boolean_explanation'):
                        answers.append(answer['boolean_explanation'])
                if answers:
                    parts.append('\n'.join([question['question'], *answers]))
            if parts:
                yield {
                    **record('averitec', f'{split}:{index}', row['claim'], urls[0]),
                    'evidence': '\n\n'.join(parts),
                    'gold': label_map[row['label']],
                    'unanswerable_placeholders_removed': omitted_placeholders,
                }


def healthfc_rows():
    label_map = {'0': SUPPORTS, '1': NEI, '2': REFUTES}
    with (RAW / 'healthfc' / 'Datensatz.csv').open(encoding='utf-8-sig') as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            if row['en_top_sentences'].strip():
                yield {
                    **record('healthfc', line, row['en_claim'], row['url']),
                    'evidence': row['en_top_sentences'],
                    'gold': label_map[row['label']],
                }


def choose_development(rows, rng):
    selected = []
    seen = set()
    for insufficient in (False, True):
        for dataset in sorted({row['dataset'] for row in rows}):
            pool = [r for r in rows if r['dataset'] == dataset and (r['omit_gold'] == NEI) == insufficient]
            rng.shuffle(pool)
            # Balance directions where both exist while retaining both sufficiency strata.
            groups = {label: [r for r in pool if r['original_gold'] == label] for label in (SUPPORTS, REFUTES)}
            taken = 0
            while taken < 25:
                previous = taken
                for choices in groups.values():
                    while choices and choices[-1]['cluster_id'] in seen:
                        choices.pop()
                    if choices and taken < 25:
                        row = choices.pop()
                        seen.add(row['cluster_id'])
                        selected.append(row)
                        taken += 1
                if previous == taken:
                    raise ValueError(f'Insufficient development claims in {dataset}')
    return selected, seen


def natural_samples(rows, used, rng):
    labels_by_claim = defaultdict(set)
    for row in rows:
        labels_by_claim[row['cluster_id']].add(row['gold'])
    dev, confirm = [], []
    for label in LABELS:
        pool = [r for r in rows if r['gold'] == label]
        rng.shuffle(pool)
        accepted = []
        for row in pool:
            cluster = row['cluster_id']
            if cluster in used or (row['dataset'] != 'vitaminc' and len(labels_by_claim[cluster]) > 1):
                continue
            used.add(cluster)
            accepted.append(row)
            if len(accepted) == 112:
                break
        if len(accepted) != 112:
            raise ValueError(f'Insufficient clean natural cases for {rows[0]["dataset"]} / {label}')
        dev.extend(accepted[:12])
        confirm.extend(accepted[12:])
    return dev, confirm


def build():
    rng = random.Random(SEED)
    all_ablated = list(ablated_rows())
    dev, dev_claims = choose_development(all_ablated, rng)
    confirm = [row for row in all_ablated if row['cluster_id'] not in dev_claims]
    used = {row['cluster_id'] for row in all_ablated}
    natural_dev, natural_confirm = [], []
    for source in (vitaminc_rows, averitec_rows, healthfc_rows):
        source_dev, source_confirm = natural_samples(list(source()), used, rng)
        natural_dev.extend(source_dev)
        natural_confirm.extend(source_confirm)
    material = Path('data/materials')
    splits = {'ablation_dev': dev, 'ablation_confirm': confirm,
              'natural_dev': natural_dev, 'natural_confirm': natural_confirm}
    for name, rows in splits.items():
        write_jsonl(material / f'{name}.jsonl', rows)
        print(name, len(rows), dict(Counter(row['dataset'] for row in rows)))


if __name__ == '__main__':
    build()
