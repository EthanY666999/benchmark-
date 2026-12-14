"""Reproduce the sealed, offline M1 Task A analysis."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np


STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parent
sys.path.insert(0, str(ROOT))

from m1_data import NEI, REFUTES, SUPPORTS
from m1_figures import COLORS, STYLE, _axes_grid
from m1_reproduce import verify_inputs
from m1_stats import _bootstrap, _divide, _summary
from m1_zroc_data import (
    PROMPTS, STATES, _read_expected_panel, _read_scored_panel, _verify_original_scores,
)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


SEED = 2026121403
RESAMPLES = 5000
MIN_VALID_FRACTION = 0.95
RETENTION_MARGIN = 0.05
MIN_MODELS = 6
METRICS = ('anchoring', 'opposite', 'hit', 'false_alarm', 'retention', 'full_accuracy')
OUTCOMES = ('original', 'opposite', 'nei', 'invalid')
CONTRASTS = ('loose', 'strict', 'paraphrase_a', 'paraphrase_b')
PROMPT_LABELS = {'strict': '严格', 'base': '原义', 'loose': '宽松',
                 'paraphrase_a': '改写 A', 'paraphrase_b': '改写 B'}


def rules_digest(stage):
    """Require the recorded rule hash and its pre-analysis decision entry."""
    declared, filename = (stage / 'TASK_A_RULES.sha256').read_text().split()
    digest = sha256((stage / 'TASK_A_RULES.md').read_bytes()).hexdigest()
    decisions = (stage.parent / 'DECISIONS.md').read_text()
    if filename != 'TASK_A_RULES.md' or declared != digest or f'`{digest}`' not in decisions:
        raise ValueError('Task A rules are missing, changed, or absent from DECISIONS.md')
    return digest


def load_panel(root):
    freeze_hash, manifest = verify_inputs(root)
    models = tuple(json.loads((root / 'plans/models.json').read_bytes()))
    if len(models) != 8:
        raise ValueError('Expected eight frozen model configurations')
    items, expected = _read_expected_panel(root, models)
    scored = _read_scored_panel(root, expected)
    _verify_original_scores(root, manifest, freeze_hash, expected, scored)

    item_ids = tuple(sorted(items))
    i_item, i_model, i_prompt, i_state = (
        {name: index for index, name in enumerate(levels)}
        for levels in (item_ids, models, PROMPTS, STATES)
    )
    counts = np.zeros((len(items), len(models), len(PROMPTS), len(STATES), len(OUTCOMES)), dtype=np.uint8)
    for shard in expected.values():
        for request, row in shard.items():
            direction = row['original_gold']
            reverse = REFUTES if direction == SUPPORTS else SUPPORTS
            verdict = scored[request][0]
            outcome = (direction, reverse, NEI, None).index(verdict)
            idx = (i_item[row['item_id']], i_model[row['model']],
                   i_prompt[row['prompt_variant']], i_state[row['condition']], outcome)
            counts[idx] = 1
    if not np.all(counts.sum(axis=-1) == 1):
        raise ValueError('A scored panel cell lacks exactly one outcome')
    return counts, models, [items[item] for item in item_ids], freeze_hash


def calculate_rates(counts, *, exclude_invalid=False):
    """Convert FULL and OMIT outcome counts into the six sealed metrics."""
    full, omit = counts[..., 0, :], counts[..., 1, :]
    end = 3 if exclude_invalid else 4
    full_n, omit_n = full[..., :end].sum(axis=-1), omit[..., :end].sum(axis=-1)
    return np.stack((
        _divide(omit[..., 0], omit_n),
        _divide(omit[..., 1], omit_n),
        _divide(omit[..., 2], omit_n),
        _divide(full[..., 2], full_n),
        _divide(omit[..., 0], omit[..., 0] + omit[..., 1]),
        _divide(full[..., 0], full_n),
    ), axis=-1)


def summarize(samples):
    summary = _summary(samples)
    if summary['bootstrap_usable'] < MIN_VALID_FRACTION * (len(samples) - 1):
        summary['interval'] = None
    return summary


def tradeoff_ratio(delta_a, delta_f, anchoring_summary):
    summary = summarize(_divide(delta_f, -delta_a))
    limits = anchoring_summary['interval']
    if delta_a[0] == 0 or limits is None or limits[0] <= 0 <= limits[1]:
        summary['interval'] = None
        summary['interval_status'] = 'anchoring_change_not_bounded_away_from_zero'
    elif summary['interval'] is None:
        summary['interval_status'] = 'insufficient_finite_replicates'
    else:
        summary['interval_status'] = 'available'
    return summary


def summarize_models(counts, rates, models):
    rates = np.concatenate((rates, rates.mean(axis=1, keepdims=True)), axis=1)
    results = {}
    base = PROMPTS.index('base')
    for index, model in enumerate((*models, 'equal_weight')):
        estimates = {}
        for prompt, variant in enumerate(PROMPTS):
            samples = rates[:, index, prompt, :]
            entry = {name: summarize(samples[:, metric]) for metric, name in enumerate(METRICS)}
            if model != 'equal_weight':
                entry['counts'] = {
                    state: dict(zip(OUTCOMES, counts[index, prompt, state_index].tolist()))
                    for state_index, state in enumerate(STATES)
                }
            estimates[variant] = entry
        contrasts = {}
        for variant in CONTRASTS:
            changes = rates[:, index, PROMPTS.index(variant), :] - rates[:, index, base, :]
            entry = {name: summarize(changes[:, metric]) for metric, name in enumerate(METRICS)}
            entry['tradeoff_ratio'] = tradeoff_ratio(changes[:, 0], changes[:, 3], entry['anchoring'])
            contrasts[f'{variant}_minus_base'] = entry
        results[model] = {'estimates': estimates, 'contrasts': contrasts}
    return results


def scopes(info):
    sources, labels = (np.array([row[index] for row in info]) for index in (1, -1))
    yield 'overall', np.ones(len(info), dtype=bool)
    for source in sorted(set(sources)):
        source_mask = sources == source
        yield str(source), source_mask
        for label in (SUPPORTS, REFUTES):
            mask = source_mask & (labels == label)
            if mask.any():
                yield f'{source}/{label}', mask


def analyze(counts, models, info):
    results = {}
    for scope, mask in scopes(info):
        selected = {meta[0]: counts[index] for index, meta in enumerate(info) if mask[index]}
        draws = _bootstrap(selected, RESAMPLES, SEED)
        observed = draws[0].astype(int)
        results[scope] = {'claims': len(selected)}
        for key, exclude in (('primary', False), ('exclude_invalid', True)):
            rates = calculate_rates(draws, exclude_invalid=exclude)
            results[scope][key] = summarize_models(observed, rates, models)
    return results


def adjudicate(overall, models):
    def drops(entry):
        interval = entry['contrasts']['loose_minus_base']['anchoring']['interval']
        return interval is not None and interval[1] < 0

    passed = [model for model in models if drops(overall[model])]
    mean_passed = drops(overall['equal_weight'])
    retention = [row['retention']['interval'] for row in overall['equal_weight']['contrasts'].values()]
    stable = all(bounds is not None and -RETENTION_MARGIN < bounds[0] <= bounds[1] < RETENTION_MARGIN
                 for bounds in retention)
    return {'label': '宽松定义能降低锚定' if mean_passed and len(passed) >= MIN_MODELS else '未建立',
            'equal_weight_passed': mean_passed, 'models_passed': passed,
            'retention_stable_within_five_pp': stable}


def plot_tradeoff(result, output):
    conditions = ('strict', 'base', 'loose')
    markers = ('s', 'o', '^')
    primary = result['strata']['overall']['primary']
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(figsize=(9, 5.8), layout='constrained')
        figure.suptitle('Residual-evidence anchoring and false alarms', fontweight='bold')
        models = []
        for index, model in enumerate(result['models']):
            color = COLORS[index]
            estimates = primary[model]['estimates']
            x = [estimates[variant]['false_alarm']['estimate'] for variant in conditions]
            y = [estimates[variant]['anchoring']['estimate'] for variant in conditions]
            models.append(axes.plot(x, y, color=color, lw=1.75, label=model)[0])
            for xi, yi, marker in zip(x, y, markers):
                axes.scatter(xi, yi, color=color, marker=marker, s=38, edgecolor='white',
                             linewidth=0.55, zorder=3)
        definitions = [Line2D([], [], marker=marker, linestyle='none', color='#516477', label=label)
                       for marker, label in zip(markers, ('Strict', 'Original', 'Loose'))]
        figure.legend(handles=models, loc='outside lower center', ncol=4, frameon=False)
        axes.legend(handles=definitions, loc='upper right', frameon=False)
        axes.set_xlabel('False alarms on full evidence (NEI)')
        axes.set_ylabel('Original-direction verdict on insufficient evidence')
        axes.set_xlim(left=-0.008)
        axes.set_ylim(bottom=0)
        axes.xaxis.set_major_formatter(PercentFormatter(1))
        axes.yaxis.set_major_formatter(PercentFormatter(1))
        _axes_grid(axes)
        figure.savefig(output, dpi=180)
        plt.close(figure)


def pp(stats):
    estimate = stats['estimate']
    if estimate is None:
        return '未定义'
    interval = stats['interval']
    suffix = f' [{100 * interval[0]:+.2f}, {100 * interval[1]:+.2f}]' if interval else '（区间未定义）'
    return f'{100 * estimate:+.2f}' + suffix


def ratio_text(stats):
    limits = stats['interval']
    if limits is None:
        return '未建立稳定区间'
    return f"{stats['estimate']:.2f} [{limits[0]:.2f}, {limits[1]:.2f}]"


def write_report(result, output):
    primary = result['strata']['overall']['primary']
    sensitivity = result['strata']['overall']['exclude_invalid']['equal_weight']['contrasts']['loose_minus_base']
    decision = result['decision']
    equal_contrasts = primary['equal_weight']['contrasts']
    loose = equal_contrasts['loose_minus_base']
    strict = equal_contrasts['strict_minus_base']
    rows = ['# M1 任务 A · 定义与锚定的取舍', '',
            f"**探索性判定为「{decision['label']}」。** 宽松减原义的等权锚定率变化为 "
            f"**{pp(loose['anchoring'])} 个百分点**，虚报率变化为 "
            f"**{pp(loose['false_alarm'])} 个百分点**。八个模型中有 "
            f"{len(decision['models_passed'])} 个锚定率变化的区间上限小于零。", '',
            f"严格减原义的等权锚定率变化为 {pp(strict['anchoring'])} 个百分点，虚报率变化为 "
            f"{pp(strict['false_alarm'])} 个百分点。宽松减原义的取舍比为 "
            f"{ratio_text(loose['tradeoff_ratio'])}，按每下降一个百分点锚定对应的虚报百分点解释。", '',
            f"剔除解析失败后，宽松减原义的等权锚定率变化为 {pp(sensitivity['anchoring'])} 个百分点，"
            f"虚报率变化为 {pp(sensitivity['false_alarm'])} 个百分点。", '',
            '## 各模型配对变化', '',
            'ΔA、ΔF 的单位为百分点。方括号内为按主张聚类的 95% 百分位区间。', '',
            '| 配置 | 宽松 ΔA | 宽松 ΔF | 宽松取舍比 | 严格 ΔA | 严格 ΔF | 严格取舍比 |',
            '| --- | --- | --- | --- | --- | --- | --- |']
    for model in (*result['models'], 'equal_weight'):
        changes = primary[model]['contrasts']
        entries = [changes[f'{variant}_minus_base'] for variant in ('loose', 'strict')]
        columns = [pp(entry[key]) if key != 'tradeoff_ratio' else ratio_text(entry[key])
                   for entry in entries for key in ('anchoring', 'false_alarm', 'tradeoff_ratio')]
        label = '八模型等权' if model == 'equal_weight' else model
        rows.append(f"| {label} | {' | '.join(columns)} |")
    rows += ['', '## 方向性错答的保持比例', '',
             '| 定义 | 保持比例 | 对原义变化（百分点，95% 区间） |', '| --- | --- | --- |']
    for variant in ('strict', 'base', 'loose', 'paraphrase_a', 'paraphrase_b'):
        estimate = primary['equal_weight']['estimates'][variant]['retention']['estimate']
        diff = '—' if variant == 'base' else pp(equal_contrasts[f'{variant}_minus_base']['retention'])
        value = '未定义' if estimate is None else f'{estimate:.2%}'
        rows.append(f'| {PROMPT_LABELS[variant]} | {value} | {diff} |')
    state = '在预设的 ±5 个百分点内稳定' if decision['retention_stable_within_five_pp'] else '未建立稳定性'
    rows += ['', f'四种非原义定义相对于原义的等权变化{state}。保持比例以方向性错答为分母，分母随定义变化。', '',
             '## 复算', '',
             '分析使用既有的 400 个共享主张，按 SufficientFacts 来源与原标签分层的结果、各定义的六项指标、'
             '响应计数与解析敏感性均见 [task_a.json](task_a.json)。'
             ' [冻结规则](TASK_A_RULES.md) · [取舍图](task_a_tradeoff.png)', '',
             '在 `M1` 目录运行。', '', '```sh',
             '.venv/bin/python -B stage3_2026_12/task_a.py --output-dir stage3_2026_12/recheck_a',
             '.venv/bin/python -B -m unittest discover -s stage3_2026_12 -p test_task_a.py -v', '```', '']
    output.write_text('\n'.join(rows), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=STAGE)
    args = parser.parse_args()
    digest = rules_digest(STAGE)
    counts, models, info, freeze = load_panel(ROOT)
    strata = analyze(counts, models, info)
    decision = adjudicate(strata['overall']['primary'], models)
    result = {'evidence_level': 'exploratory', 'cost_cny': 0, 'rules_sha256': digest,
              'original_freeze_sha256': freeze, 'executed_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
              'claims': len(info), 'models': models, 'bootstrap_seed': SEED, 'bootstrap_resamples': RESAMPLES,
              'decision': decision, 'strata': strata}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / 'task_a.json'
    output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    write_report(result, args.output_dir / 'TASK_A_RESULTS.md')
    plot_tradeoff(result, args.output_dir / 'task_a_tradeoff.png')
    print(f"{decision['label']} · {len(decision['models_passed'])}/{len(models)} models · {output}")


if __name__ == '__main__':
    main()
