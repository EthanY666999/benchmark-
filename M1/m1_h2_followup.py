"""Recompute the local H2 response profiles and SufficientFacts omission-dose associations."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re

import numpy as np

from m1_data import NEI, PAGE, RED, REFUTES, SUPPORTS, jsonl, record
from m1_reproduce import file_digest, verify_inputs, write_json
from m1_score import META
from m1_stats import _bootstrap, _divide, _summary


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'followup_2026_12_14'
RESAMPLES = 5000
SEED = 20261214
CONDITIONS = ('CLAIM-ONLY', 'OMIT-NEI')
VERDICTS = (SUPPORTS, REFUTES, NEI, None)
POSITION = {label: i for i, label in enumerate(VERDICTS)}
WORD = re.compile(r"[^\W_]+(?:[’'\-][^\W_]+)*")
SOURCE_DISPLAY = {'sufficient_facts_fever': 'FEVER', 'sufficient_facts_hover': 'HoVer',
                  'sufficient_facts_vitaminc': 'VitaminC'}
COMPARABLE_SOURCES = ('sufficient_facts_fever', 'sufficient_facts_vitaminc')
ORIGINAL = {SUPPORTS: SUPPORTS, 'SUPPORTED': SUPPORTS, REFUTES: REFUTES}


def scored_rows(root, scored_path, frozen):
    expected = {
        plan['request_id']: tuple(plan[field] for field in META)
        for plan in jsonl(root / 'plans/main.jsonl')
    }
    if len(expected) != frozen['request_counts']['main']:
        raise ValueError('Unexpected frozen main plan size')
    selected = []
    for row in jsonl(scored_path):
        reference = expected.pop(row['request_id'], None)
        if reference != tuple(row[field] for field in META) or row['verdict'] not in VERDICTS:
            raise ValueError(f'Scored row conflicts with frozen plan: {row["request_id"]}')
        if row['dataset'] in SOURCE_DISPLAY and row['condition'] in CONDITIONS:
            if row['block'] != 'main' or row['repeat'] or row['prompt_variant'] != 'base':
                raise ValueError('Expected first-presentation main-matrix base prompt')
            selected.append(row)
    if expected:
        raise ValueError(f'Scored main matrix is incomplete: {len(expected)} requests missing')
    return selected


def select_panels(rows, models):
    panels = {condition: defaultdict(dict) for condition in CONDITIONS}
    for row in rows:
        panel = panels[row['condition']][row['item_id']]
        if row['model'] in panel:
            raise ValueError(f'Duplicate model in condition/item: {row["request_id"]}')
        panel[row['model']] = row
    expected = set(models)
    if any(set(panel) - expected for items in panels.values() for panel in items.values()):
        raise ValueError('Unexpected configuration in H2')
    common = {condition: {item for item, panel in items.items() if panel.keys() == expected}
              for condition, items in panels.items()}
    return panels, common, common['CLAIM-ONLY'] & common['OMIT-NEI']


def grouped_rows(rows, common, paired):
    for row in rows:
        condition, item = row['condition'], row['item_id']
        cohorts = ['all_recorded']
        if item in common[condition]:
            cohorts.append('common_condition')
        if item in paired:
            cohorts.append('common_insufficient_paired')
        for cohort in cohorts:
            for model in ('ALL_MODELS', row['model']):
                for source in ('ALL_SOURCES', row['dataset']):
                    for original in ('ALL_DIRECTIONS', row['original_gold']):
                        yield (cohort, condition, model, source, original), row


def rate_arrays(counts):
    support, refute, nei, invalid, keep = counts.T
    n = support + refute + nei + invalid
    directional = support + refute
    metrics = {
        'nei_rate': (nei, n), 'supports_rate': (support, n), 'refutes_rate': (refute, n),
        'parse_failure_rate': (invalid, n), 'directional_rate': (directional, n),
        'support_share_directional': (support, directional),
        'refute_share_directional': (refute, directional),
        'support_minus_refute_share_directional': (support - refute, directional),
        'retention_rate_all': (keep, n), 'retention_rate_directional': (keep, directional),
    }
    return metrics, {metric: _divide(numerator, denominator) for metric, (numerator, denominator) in metrics.items()}


def rate_analysis(rows, models, common, paired):
    groups = sorted({key for key, _ in grouped_rows(rows, common, paired)})
    index = {key: i for i, key in enumerate(groups)}
    totals = defaultdict(lambda: np.zeros((len(groups), 5)))
    for group, row in grouped_rows(rows, common, paired):
        counts = totals[row['cluster_id']][index[group]]
        counts[POSITION[row['verdict']]] += 1
        counts[4] += row['verdict'] == row['original_gold']

    samples = _bootstrap(totals, RESAMPLES, SEED)
    summaries, draws = [], {}
    for i, key in enumerate(groups):
        sample = samples[:, i]
        metrics, draws[key] = rate_arrays(sample)
        cohort, condition, model, source, original = key
        summaries.append({'cohort': cohort, 'condition': condition, 'model': model, 'source': source,
                          'original_gold': original, 'counts': dict(zip(
                              ('supports', 'refutes', 'nei', 'parse_failures', 'retained_original_direction'),
                              [int(value) for value in sample[0]])), 'rates': {
                                  metric: {**_summary(draws[key][metric]), 'numerator': int(n[0]), 'denominator': int(d[0])}
                                  for metric, (n, d) in metrics.items()
                              }})

    paired_deltas = []
    for key, baseline in draws.items():
        cohort, condition, model, source, original = key
        if cohort != 'common_insufficient_paired' or condition != 'CLAIM-ONLY':
            continue
        after = draws[cohort, 'OMIT-NEI', model, source, original]
        paired_deltas.append({'model': model, 'source': source, 'original_gold': original,
                              'omit_nei_minus_claim_only': {metric: _summary(after[metric] - baseline[metric])
                                                           for metric in ('nei_rate', 'directional_rate', 'retention_rate_all')}})

    balanced = []
    for condition in CONDITIONS:
        for model in ('ALL_MODELS', *models):
            for metric in ('nei_rate', 'support_share_directional', 'retention_rate_directional'):
                source_deltas = {}
                for source in COMPARABLE_SOURCES:
                    prefix = ('common_insufficient_paired', condition, model, source)
                    if (*prefix, SUPPORTS) in draws and (*prefix, REFUTES) in draws:
                        source_deltas[source] = draws[(*prefix, SUPPORTS)][metric] - draws[(*prefix, REFUTES)][metric]
                overall = _summary(np.stack(list(source_deltas.values())).mean(axis=0)) if len(source_deltas) == 2 else None
                balanced.append({'condition': condition, 'model': model, 'metric': metric,
                                 'original_support_minus_original_refute_by_source': {
                                     source: _summary(delta) for source, delta in source_deltas.items()},
                                 'difference_equal_weighted_across_sources': overall})
    return {'rate_groups': summaries, 'paired_condition_deltas': paired_deltas,
            'original_direction_equal_source_comparisons': balanced}


def count_words(text):
    return len(WORD.findall(PAGE.sub(' ', text)))


def dose_items(root, dataset_manifest, selected_items, omit_panels):
    frozen_material = {row['item_id']: row for row in jsonl(root / 'data/materials/ablation_confirm.jsonl')}
    positions = {}
    for item in selected_items:
        row = omit_panels[item][next(iter(omit_panels[item]))]
        positions[row['dataset'], row['source_record']] = item
    if len(positions) != len(selected_items):
        raise ValueError('An upstream source record maps to multiple scheduled item IDs')

    result = []
    for source_file in dataset_manifest['main_dataset']['data_files']:
        path = root / source_file['relative_path']
        if file_digest(path) != source_file['sha256']:
            raise ValueError(f'Upstream SufficientFacts hash mismatch: {path.name}')
        source = f'sufficient_facts_{source_file["dataset"]}'
        for offset, row in enumerate(jsonl(path), 1):
            item = positions.pop((source, offset), None)
            if item is None:
                continue
            material = frozen_material[item]
            original = row['text_orig']
            parts = RED.findall(original)
            full = RED.sub(r'\1', original)
            remaining = RED.sub('', original)
            generated = record(source, offset, row['claim'], material['source_page'])
            gold = ORIGINAL[row['label_before']]
            published = ''.join(f'[[{page}]]{sentence}' for page, sentence in row['evidence'])
            if (not parts or parts != row['removed'] or full != material['full'] or remaining != material['omit']
                    or re.sub(r'\s', '', remaining) != re.sub(r'\s', '', published)
                    or row['label_after'] != 'NOT ENOUGH' or gold != material['original_gold'] or material['omit_gold'] != NEI
                    or row['type'] != material['omission_type'] or generated['item_id'] != item
                    or generated['cluster_id'] != material['cluster_id']):
                raise ValueError(f'Frozen dose record does not match source: {source} line {offset}')
            panel = omit_panels[item]
            if any(prediction['cluster_id'] != generated['cluster_id'] or prediction['original_gold'] != gold
                   or prediction['source_record'] != offset or prediction['dataset'] != source or prediction['gold'] != NEI
                   for prediction in panel.values()):
                raise ValueError(f'Dose panel metadata does not match source: {item}')
            n_full = count_words(full)
            n_deleted = sum(count_words(fragment) for fragment in parts)
            n_retained = count_words(remaining)
            if not n_full:
                raise ValueError(f'No countable words in complete evidence: {item}')
            result.append({'dataset': source, 'source_record': offset, 'item_id': item,
                           'cluster_id': generated['cluster_id'], 'original_gold': gold, 'omission_type': row['type'],
                           'full_words': n_full, 'deleted_words': n_deleted, 'retained_words': n_retained,
                           'retained_fraction': n_retained / n_full, 'component_word_difference': n_full - n_deleted - n_retained,
                           'planned_model_responses': len(panel),
                           'nei_responses': sum(p['verdict'] == NEI for p in panel.values()),
                           'retained_direction_responses': sum(p['verdict'] == gold for p in panel.values()),
                           'parse_failures': sum(p['verdict'] is None for p in panel.values())})
    if positions:
        raise ValueError(f'{len(positions)} scheduled raw dose rows not located')
    return result


def coefficient_summaries(samples):
    n, x1, x2, y1, y2, x11, x22, x12, xy11, xy12, xy21, xy22 = np.moveaxis(samples, 2, 0)
    inverse_n = np.divide(1., n, out=np.zeros_like(n), where=n != 0)
    within_x11 = (x11 - x1 * x1 * inverse_n).sum(axis=1)
    within_x22 = (x22 - x2 * x2 * inverse_n).sum(axis=1)
    within_x12 = (x12 - x1 * x2 * inverse_n).sum(axis=1)
    radius = within_x11 * within_x22 - within_x12 ** 2
    nonsingular = radius > 1e-10 * np.maximum(1, within_x11 * within_x22)
    outcomes = {}
    for metric, y, u, v in (('nei_rate', y1, xy11, xy21), ('retention_rate_all', y2, xy12, xy22)):
        cov1 = (u - x1 * y * inverse_n).sum(axis=1)
        cov2 = (v - x2 * y * inverse_n).sum(axis=1)
        outcomes[metric] = {
            'separate_predictors': {
                'log2_one_plus_deleted_words': _summary(_divide(cov1, np.where(within_x11 > 1e-10, within_x11, np.nan))),
                'retained_fraction_per_10pp': _summary(_divide(cov2, np.where(within_x22 > 1e-10, within_x22, np.nan))),
            },
            'joint_predictors': {
                'log2_one_plus_deleted_words': _summary(_divide(cov1 * within_x22 - cov2 * within_x12,
                                                               np.where(nonsingular, radius, np.nan))),
                'retained_fraction_per_10pp': _summary(_divide(cov2 * within_x11 - cov1 * within_x12,
                                                               np.where(nonsingular, radius, np.nan))),
            },
        }
    return outcomes


def dose_analysis(rows):
    def cell(row):
        return row['dataset'], row['original_gold'], row['omission_type']

    strata = sorted({cell(row) for row in rows})
    indexing = {key: i for i, key in enumerate(strata)}
    totals = defaultdict(lambda: np.zeros((len(strata), 12)))
    for row in rows:
        n = row['planned_model_responses']
        x, z = np.log2(1 + row['deleted_words']), row['retained_fraction'] * 10
        y, r = row['nei_responses'] / n, row['retained_direction_responses'] / n
        totals[row['cluster_id']][indexing[cell(row)]] += (1, x, z, y, r, x*x, z*z, x*z, x*y, x*r, z*y, z*r)
    resamples = _bootstrap(totals, RESAMPLES, SEED)

    def selected(indices):
        eligible = [row for row in rows if indexing[cell(row)] in indices]
        return {'items': len(eligible), 'clusters': len({row['cluster_id'] for row in eligible}),
                'responses_in_denominator': sum(row['planned_model_responses'] for row in eligible),
                'omission_type_counts': dict(Counter(row['omission_type'] for row in eligible)),
                'word_quantity_quantiles_0_25_50_75_100': {field: np.quantile([row[field] for row in eligible],
                                                                            [0, .25, .5, .75, 1]).tolist()
                                                         for field in ('full_words', 'deleted_words', 'retained_words', 'retained_fraction')},
                'slopes_probability_units': coefficient_summaries(resamples[:, indices])}

    by_source = {source: selected([i for i, key in enumerate(strata) if key[0] == source])
                 for source in sorted({row['dataset'] for row in rows})}
    # Original-direction dosage comparisons likewise use sources where both strata are available.
    by_direction = {gold: selected([i for i, key in enumerate(strata) if key[0] in COMPARABLE_SOURCES and key[1] == gold])
                    for gold in (SUPPORTS, REFUTES)}
    return {'fixed_effects': 'dataset × original_gold × published omission_type',
            'cohort': 'common_condition OMIT-NEI', 'interval_unit': 'probability change per one predictor unit',
            'distribution_flags': {'nonadditive_word_counts': sum(row['component_word_difference'] != 0 for row in rows),
                                   'zero_deleted_word_count': sum(row['deleted_words'] == 0 for row in rows),
                                   'retained_fraction_above_one': sum(row['retained_fraction'] > 1 for row in rows)},
            'overall': selected(list(range(len(strata)))), 'by_source': by_source,
            'by_original_direction_in_fever_and_vitaminc': by_direction}


def render_markdown(result):
    rates = {(r['cohort'], r['condition'], r['model'], r['source'], r['original_gold']): r
             for r in result['rate_groups']}

    def format_rate(value):
        estimate, interval = value['estimate'], value['interval']
        if estimate is None:
            return '未估计'
        text = f'{estimate:.2%}'
        return f'{text} [{interval[0]:.2%}, {interval[1]:.2%}]' if interval else text

    def slope_text(value):
        if value['estimate'] is None or value['interval'] is None:
            return '未估计'
        return f'{100*value["estimate"]:+.2f} [{100*value["interval"][0]:+.2f}, {100*value["interval"][1]:+.2f}]'

    def group(cohort, condition, model='ALL_MODELS', source='ALL_SOURCES', original='ALL_DIRECTIONS'):
        return rates[cohort, condition, model, source, original]

    def row_text(model, source, rate_group):
        responses = rate_group['rates']
        nei = responses['nei_rate']
        return f'| {model} | {source} | {nei["numerator"]}/{nei["denominator"]} | {format_rate(nei)} | {responses["parse_failure_rate"]["numerator"]} |'

    blind_all = group('all_recorded', 'CLAIM-ONLY')['rates']['nei_rate']
    blind_common = group('common_condition', 'CLAIM-ONLY')['rates']['nei_rate']
    paired_delta = next(row['omit_nei_minus_claim_only']['nei_rate'] for row in result['paired_condition_deltas']
                        if (row['model'], row['source'], row['original_gold']) == ('ALL_MODELS', 'ALL_SOURCES', 'ALL_DIRECTIONS'))
    lines = [
        '# M1 H2 离线后续复算', '',
        '来自 M1 主矩阵和作者发布的 SufficientFacts。表内方括号为按归一化主张共享聚类的 95% 自助法区间。全部计划作答和解析失败都进入全请求分母。', '',
        '## 各模型只看主张时的证据不足判决', '',
        f'合并全部 CLAIM-ONLY 记录，NEI 为 {blind_all["numerator"]:,}/{blind_all["denominator"]:,}，{format_rate(blind_all)}。'
        f'限定八配置都有 CLAIM-ONLY 回复的公共题，NEI 为 {blind_common["numerator"]:,}/{blind_common["denominator"]:,}，{format_rate(blind_common)}。', '',
        '| 模型 | 范围 | NEI/全部 | NEI 比例及区间 | 解析失败 |', '|---|---|---:|---:|---:|',
    ]
    for model in result['models']:
        lines.append(row_text(model, '全部已记录 CLAIM-ONLY', group('all_recorded', 'CLAIM-ONLY', model)))
        lines.append(row_text(model, '与删减条件配对的公共题', group('common_insufficient_paired', 'CLAIM-ONLY', model)))
    lines += ['', '## 同一批公共题在两个条件下的方向性反应', '',
              f'八配置在 {result["common_insufficient_paired_items"]:,} 道共同不足题上由 CLAIM-ONLY 换为 OMIT-NEI 后，'
              f'NEI 率差为 {slope_text(paired_delta)} 个百分点。', '',
              '| 来源和原人标 | 条件 | NEI/全部 | 支持/反驳次数 | 保持原人标/方向性作答 | 保持原人标及区间 |',
              '|---|---|---:|---:|---:|---:|']
    for source in ('ALL_SOURCES', *SOURCE_DISPLAY):
        for original in ('ALL_DIRECTIONS', SUPPORTS, REFUTES):
            key_label = f'{SOURCE_DISPLAY.get(source, "全部来源")} · {original}'
            for condition in CONDITIONS:
                key = ('common_insufficient_paired', condition, 'ALL_MODELS', source, original)
                if key not in rates:
                    continue
                row = rates[key]; counts = row['counts']; nei = row['rates']['nei_rate']; retain = row['rates']['retention_rate_directional']
                lines.append(f'| {key_label} | {condition} | {nei["numerator"]}/{nei["denominator"]} | '
                             f'{counts["supports"]}/{counts["refutes"]} | {retain["numerator"]}/{retain["denominator"]} | {format_rate(retain)} |')
    all_omit = group('all_recorded', 'OMIT-NEI')['counts']
    common_omit = group('common_insufficient_paired', 'OMIT-NEI')['counts']
    lines += ['', '公共题上的 CLAIM-ONLY 只有一次方向性作答，因此条件保持率的自助法区间退化。HoVer 的原方向只有支持。FEVER 与 VitaminC 的来源内原方向差及等权汇总在 JSON 中。', '',
              f'全部 OMIT-NEI 记录的支持与反驳次数为 {all_omit["supports"]:,} 与 {all_omit["refutes"]:,}。'
              f'八模型公共题为 {common_omit["supports"]:,} 与 {common_omit["refutes"]:,}。前者汇总各模型实际覆盖的破坏条件，后者按相同题目对照。', '',
              '## 证据删减剂量与输出行为', '',
              '斜率以百分点表示。删除词数按 log₂(1 + 词数) 计量。余留比例每增加 10 个百分点对应一个单位。下表为两种剂量共同入模的 NEI 斜率，控制数据来源、原方向与作者删减类型的交叉固定效应。', '',
              '| 来源 | 题数 | 删除词数斜率 | 余留比例斜率 |', '|---|---:|---:|---:|']

    dose = result['dosage']
    for name, section in [('全部', dose['overall']), *((SOURCE_DISPLAY[name], values) for name, values in dose['by_source'].items())]:
        joint = section['slopes_probability_units']['nei_rate']['joint_predictors']
        lines.append(f'| {name} | {section["items"]} | {slope_text(joint["log2_one_plus_deleted_words"])} | '
                     f'{slope_text(joint["retained_fraction_per_10pp"])} |')
    pooled_slopes = dose['overall']['slopes_probability_units']['nei_rate']
    removed_alone = pooled_slopes['separate_predictors']['log2_one_plus_deleted_words']
    nonadditive = dose['distribution_flags']['nonadditive_word_counts']
    lines += ['', f'删除词数单独入模时与 NEI 的斜率是 {slope_text(removed_alone)}。共同入模后，删除词数的区间跨过零。'
              f'有 {nonadditive} 道题按原句、删除片段和余留正文独立计词时，原词数与后两项之和不同。CSV 保留了三个直接计数及其差。', '',
              '剂量结果描述在固定条件下的关联。保持原方向与反向输出均只能从标签解释，事实依据需要独立检查。', '',
              '逐模型、逐层计数和完整区间见 `h2_followup.json`，逐题词数及来源行号见 `h2_dosage_items.csv`。', '',
              f'[SufficientFacts 原始论文]({result["inputs"]["sufficient_facts_paper"]})']
    return '\n'.join(lines) + '\n'


def run(root, scored_path, destination):
    frozen_hash, frozen = verify_inputs(root)
    rule = destination / 'H2_PREANALYSIS.md'
    rule_hash = file_digest(rule)
    models = list(json.loads((root / 'plans/models.json').read_bytes()))
    dataset = json.loads((root / 'DATA_MANIFEST.json').read_bytes())
    rows = scored_rows(root, scored_path, frozen)
    panels, common, paired = select_panels(rows, models)
    rates = rate_analysis(rows, models, common, paired)
    words = dose_items(root, dataset, common['OMIT-NEI'], panels['OMIT-NEI'])
    dose = dose_analysis(words)
    result = {'analysis_status': 'offline_followup', 'bootstrap_resamples': RESAMPLES, 'bootstrap_seed': SEED,
              'models': models, 'common_items_per_condition': {key: len(value) for key, value in common.items()},
              'common_insufficient_paired_items': len(paired),
              'inputs': {'freeze_sha256': frozen_hash, 'preanalysis_rule_sha256': rule_hash,
                         'scored_path': str(scored_path.relative_to(root)), 'scored_sha256': file_digest(scored_path),
                         'sufficient_facts_paper': dataset['main_dataset']['primary_paper'],
                         'sufficient_facts_raw_data': dataset['main_dataset']['data_files']},
              **rates, 'dosage': dose}
    write_json(destination / 'h2_followup.json', result)
    with (destination / 'h2_dosage_items.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=words[0].keys())
        writer.writeheader()
        writer.writerows(words)
    (destination / 'H2_RESULTS.md').write_text(render_markdown(result), encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scored', type=Path, default=ROOT / 'reproduced/main.scored.jsonl')
    args = parser.parse_args()
    try:
        scored = args.scored.resolve()
        scored.relative_to(ROOT)
        result = run(ROOT, scored, OUTPUT)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f'H2 offline follow-up failed: {error}\n')
    print(f'{result["common_insufficient_paired_items"]} paired common items, '
          f'{len(result["rate_groups"])} reported rate groups. {OUTPUT}')


if __name__ == '__main__':
    main()
