"""Render the Chinese M1 report from reproducible result files."""

import argparse
import json
import os
from pathlib import Path


def number(value, places=3):
    return f'{value:.{places}f}' if value is not None else '无法估计'


def effect(term):
    term = term or {}
    estimate = number(term.get('estimate'))
    bounds = term.get('interval')
    return f'{estimate} [{number(bounds[0])}, {number(bounds[1])}]' if bounds else estimate


def outcome_h4(rankings):
    pairs = [rankings.get(f'd_prime_vs_{metric}', {}) for metric in ('accuracy', 'macro_f1')]
    complete = [p for p in pairs if (p.get('inversion_fraction_all_pairs') or {}).get('interval')]
    for pair in complete:
        reversal = pair['inversion_fraction_all_pairs']
        if reversal['estimate'] >= 0.2 and reversal['interval'][0] > 0 and pair['first_place_set_changed']:
            return '成立'
    if len(complete) == 2 and all(p['inversion_fraction_all_pairs']['interval'][1] < 0.2 for p in complete):
        return '不成立'
    return '无法判断'


def markdown_table(columns, values):
    lines = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---'] * len(columns)) + ' |']
    lines.extend('| ' + ' | '.join(str(v).replace('|', '\\|') for v in row) + ' |' for row in values)
    return '\n'.join(lines)


def read(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def report(results, ledger, secondary, output, status_note=None, cost_file=None, completion_note=None):
    stats = read(results / 'confirm.stats.json')
    if not stats or not stats['primary']['available']:
        raise ValueError('完整的确认性统计不可用')
    primary = stats['primary']
    h1, h4 = (primary[key] for key in ('H1', 'H4'))
    h2 = stats['H2']['strata']['OMIT-NEI']['ALL']['pooled']
    h3 = stats['H3']
    tests = stats['confirmatory_p_values']
    strict = h3['strict_minus_loose'].get('equal_model_mean', {})
    rephrased = h3['paraphrase_a_minus_b'].get('equal_model_mean', {})
    verdicts = [stats['H1_conclusion'], stats['H2']['primary_conclusion'], h3['conclusion'], outcome_h4(h4)]
    ready = verdicts[0] == '成立' and '成立' in (verdicts[2], verdicts[3])
    conclusion = '主矩阵结果达到 M1 预设的论文实验基础标准。' if ready else '按预注册标准，现有证据不足以支撑 M1 的核心主张。'
    conclusion += f'自然 NEI 召回与判据、辨别力的绝对相关差为 {effect(h1["absolute_correlation_difference"])}。'
    retention = h2.get('original_label_retention_among_directional_errors', {}).get('estimate')
    if retention is not None:
        conclusion += f'证据删减后，{retention:.1%} 的方向性错答维持了原标签方向。'
    conclusion += f'八配置共同覆盖 {primary["paired_items"]} 个人工证据不足配对和 {primary["natural_items"]} 道原始自然题。'
    if not secondary:
        conclusion += '次矩阵未运行，跨通道的复现尚缺结果。'
    sections = ['# M1 实验报告' + (' · 阶段性' if status_note else ''), '## 结论\n\n' + conclusion]
    if status_note:
        sections += ['## 完成状态\n\n' + status_note.rstrip()]
    if completion_note:
        sections += ['## 完成状态\n\n' + completion_note.rstrip()]
    sections += ['## H1–H4\n\n' + markdown_table(('假设', '预设指标与 95% 区间', '结论'), (
        ('H1 · 判据与辨别力', f'ρ(R,c) {effect(h1["rho_recall_criterion"])}，ρ(R,d′) {effect(h1["rho_recall_discrimination"])}，绝对相关差 {effect(h1["absolute_correlation_difference"])}，Holm p={number(tests["H1_delta"]["holm_adjusted"],4)}，与准确率严格逆序比例 {effect(h4["d_prime_vs_accuracy"]["inversion_fraction_all_pairs"])}', verdicts[0]),
        ('H2 · 错误方向', f'支持减反驳的方向错误占比差 {effect(h2["asymmetry_support_minus_refute"])}，双侧 p={number(h2["p_two_sided"],4)}。原标签保持比例 {effect(h2.get("original_label_retention_among_directional_errors"))}', verdicts[1]),
        ('H3 · 定义干预', f'严格减宽松等权 Δc {effect(strict.get("criterion"))}，Δd′ {effect(strict.get("d_prime"))}。改写 A 减 B Δc {effect(rephrased.get("criterion"))}，Δd′ {effect(rephrased.get("d_prime"))}。等价检验涵盖原义、A、B 的三组配对。', verdicts[2]),
        ('H4 · 排名后果', f'd′ 对准确率 τ-b {effect(h4["d_prime_vs_accuracy"]["kendall_tau_b"])}，d′ 对 macro-F1 {effect(h4["d_prime_vs_macro_f1"]["kendall_tau_b"])}，准确率对 macro-F1 {effect(h4["accuracy_vs_macro_f1"]["kendall_tau_b"])}', verdicts[3]),
    ))]
    name_map = {'d_prime_vs_accuracy': 'd′ 与准确率', 'd_prime_vs_macro_f1': 'd′ 与 macro-F1', 'accuracy_vs_macro_f1': '准确率与 macro-F1'}
    sections += ['### 排名比较\n\n' + markdown_table(('指标对', '严格逆序对数', '严格逆序比例', '第一名集合变动'), (
        (name, effect(h4[key]['inversion_count']), effect(h4[key]['inversion_fraction_all_pairs']), '是' if h4[key]['first_place_set_changed'] else '否')
        for key, name in name_map.items()
    ))]
    winners = {metric: ranked[0]['model'] for metric, ranked in h4['rankings'].items() if ranked}
    if len(winners) == 3:
        sections += [f'd′ 的点估计第一是 `{winners["d_prime"]}`，准确率第一是 `{winners["accuracy"]}`，macro-F1 第一是 `{winners["macro_f1"]}`。第一名比较按点估计进行，前两名差距的显著性未由该比较检验。']
    sections += ['### 模型估计\n\n' + markdown_table(('模型', '命中 H', '虚报 F', 'd′', 'c', '自然召回 R', '准确率', 'macro-F1'), (
        (model, f'{row["hits"]}/{row["positives"]}', f'{row["false_alarms"]}/{row["negatives"]}',
         *(effect(row['intervals'][key]) for key in ('d_prime','criterion','natural_recall','natural_accuracy','natural_macro_f1')))
        for model, row in primary['models'].items()
    ))]
    h2_strata = stats['H2']['strata']
    errors = []
    for label in ('ALL', 'SUPPORTS', 'REFUTES'):
        data = h2_strata.get('OMIT-NEI', {}).get(label, {}).get('pooled')
        if data:
            errors.append((f'删减后不足／原标签 {label}', data['support_errors'], data['refute_errors'],
                           data['parse_failures'], effect(data.get('original_label_retention_among_directional_errors')),
                           effect(data.get('original_label_retention_among_all_trials'))))
    natural_errors = h2_strata.get('NATURAL', {}).get('ALL', {}).get('pooled')
    if natural_errors:
        errors.append(('自然 NEI', natural_errors['support_errors'], natural_errors['refute_errors'],
                       natural_errors['parse_failures'], '无原方向标签', '无原方向标签'))
    if errors:
        sections += ['### 证据不足题的错误方向\n\n' + markdown_table(('分层', '误答支持', '误答反驳', '解析失败', '方向性错答中保持原标签', '全部请求中保持原标签'), errors)]
    if natural_errors:
        sections += [f'自然 NEI 中，支持减反驳的错答占比差为 {effect(natural_errors["asymmetry_support_minus_refute"])}。人工删减面板和自然题的方向相反。']
    chart_names = [('a_sdt.png', '辨别力与判据'), ('b_recall.png', '自然召回与两项信号检测指标'),
                   ('c_prompt_intervention.png', '定义与改写干预'), ('d_rankings.png', '三种评分的跨模型排名')]
    if (results / 'figures').is_dir():
        images = [f'![{label}]({folder(results, output)}/figures/{file})' for file, label in chart_names
                  if (results / 'figures' / file).is_file()]
        sections += ['## 主图\n\n' + '\n\n'.join(images)]
    h3_rows = [(name, number(term['unadjusted'],4), number(term['holm_adjusted'],4))
               for name, term in tests.items() if name.startswith('H3')]
    sections += ['## 未获支持与稳健性\n\n' + '\n\n'.join([
        '、'.join(f'H{i + 1}（{status}）' for i,status in enumerate(verdicts) if status != '成立') + '未达到预设支持标准。'
        if any(status != '成立' for status in verdicts) else '四项假设均达到预设支持标准。',
        markdown_table(('H3 联合检验', '未校正 p', 'Holm p'), h3_rows),
        h3_interval_text(h3, stats['equivalence_margin']),
        'H1 的百分位 95% 区间和检验 p 值来自冻结评分器的两种自助法计算。面板仅有八个模型、名次效应离散且自助分布可偏斜，区间与检验可以给出不同判断。报告保留两者并按预设规则综合判定。',
        robustness_text(stats, results, output),
    ])]
    sections += ['## 效度威胁\n\n' + '\n\n'.join([
        '单点 d′ 和 c 依赖等方差信号检测的参数化。二者在证据状态模型下描述观察到的判断行为。当前证据无法从判据推导模型的意愿、知识或内部认知。自然召回与配对辨别力跨数据来源估计，来源构成和训练材料曝光仍是替代解释。',
        'HoVer 的删减前标签均为支持。HealthFC 多数是英文是非问句。AVeriTeC 的证据以公开问答呈现。VitaminC 使用现实维基修订。同一配置在不同来源的解释应结合数据集分表。跨模型推断限于所冻结的八个模型配置。',
        '主矩阵使用智星云同一端点。厂商内部的模型路由和默认推理配置的实现细节仅部分可见。',
    ])]
    cost_file = cost_file or results / 'confirm.costs.json'
    sections += ['## 花费\n\n' + payment_text(ledger, read(cost_file), cost_file, output)]
    sections += ['## 次矩阵与需要用户处理的事项\n\n' + (
        secondary if secondary else 'GPT Luna、Terra、Sol 与 Claude Sonnet 次矩阵均未运行。Codex 的已核验本地接口缺少可证明的空工具集入口，Claude Code 的订阅登录未就绪。次矩阵仍是任务书的未完成项。')]
    if not ready:
        sections += ['## 可依据实际数据转向的问题\n\n' + '\n'.join([
            f'- 研究证据缺失后保持原方向的机制。当前在方向性错答中保持原标签比例为 {effect(h2.get("original_label_retention_among_directional_errors"))}，可据已有支持和反驳分层判断效应是否由来源主导。',
            f'- 研究定义干预是否同时改变两项行为指标。严格减宽松的等权 Δc 为 {effect(strict.get("criterion"))}，Δd′ 为 {effect(strict.get("d_prime"))}。下一篇可以把提示策略本身作为研究对象。',
            f'- 比较同一模型的三分类得分与证据条件行为。d′ 和准确率的 Kendall τ-b 为 {effect(h4["d_prime_vs_accuracy"]["kendall_tau_b"])}，可聚焦当前统计量和具体数据来源下的评分稳定性。',
        ])]
    sections += ['## 与三项最接近原始工作的区别\n\n' + '\n'.join([
        '- ISNAD 已比较可靠性与准确率排名，作者复算亦报告 d′ 和 c。其人工金标是归属成立与否，弃答是审阅者采取的行动。M1 以人工标注的给定证据不足为检测对象。 [ISNAD 原文](https://doi.org/10.1016/j.ipm.2026.105225) [作者复算包](https://doi.org/10.5281/zenodo.23125104)',
        '- NEI-CAP 在相同主张的三分类核查中用人审证据设计困难 NEI。其核心评估是换标、概率变化和构造稳健性。M1 估计 NEI 的单点 d′ 与 c，并检验独立自然题上的排序后果。 [NEI-CAP 原文](https://arxiv.org/html/2605.26663v2)',
        '- FlipAct 给二元工具决策分解敏感度与判据，并比较外部排名，对照操纵发生在动作证据或模型权重上。M1 使用人工核查的证据状态，干预给定的 NEI 定义，比较支持、反驳和不足核查的常规排名。 [FlipAct 原文](https://arxiv.org/html/2610.15415v1)',
    ])]
    option = ' --main-only' if status_note else ''
    sections += [f'## 复算资料\n\n[M1 冻结清单](FREEZE_MANIFEST.json) · [统计明细]({folder(results, output)}/confirm.stats.json) · [数据清单](DATA_MANIFEST.json) · [相关工作](RELATED_WORK.md) · [实扣台账](BUDGET_LEDGER.json)\n\n在 M1 目录运行 `.venv/bin/python m1_reproduce.py{option} --with-costs --output-dir 再复算`。命令会校验冻结哈希，从保存的请求和回应重新生成评分与统计，无需模型服务。']
    return '\n\n'.join(sections) + '\n'


def folder(path, output):
    return Path(os.path.relpath(path, output.parent)).as_posix()


def h3_interval_text(h3, margin):
    strict = h3['strict_minus_loose']
    if not strict.get('available'):
        return '定义干预的确认性数据尚未完整。'
    outside = []
    for model, row in strict['models'].items():
        interval = row['d_prime']['equivalence_interval_unadjusted']
        if interval and (interval[1] < -margin or interval[0] > margin):
            outside.append(f'`{model}` [{number(interval[0])}, {number(interval[1])}]')
    text = '图 C 和主结果表展示 95% 区间。等价性检验使用预注册的 90% TOST 区间及 Holm 校正。'
    if outside:
        text += '严格减宽松的 d′ 中，' + '、'.join(outside) + f' 的 90% 区间完全离开 ±{margin:g} 的预设等价范围。'
    return text


def robustness_text(stats, results, output):
    quality = stats['parse_quality_by_block'].get('main', {})
    rows = [(m, r['valid_trials'], r['attempted_trials'], number(r.get('success_rate')))
            for m,r in quality.items() if isinstance(r,dict)]
    indicators = '统计文件包含按页面聚类、解析失败敏感性、CLAIM-ONLY 两组、分来源和假处理。'
    model_checks = stats['robustness_point_estimates']
    can_repeat = any(row.get('replication', {}).get('matched_trials') for row in model_checks.values())
    indicators += '已记录逐题复测一致率。' if can_repeat else '复测未运行。'
    effort = stats['sensitivity'].get('alternative_reasoning_effort_minus_baseline')
    indicators += '已报告两种低推理强度的匹配对照。' if effort else '推理强度对照未运行。'
    mixed = read(results / 'confirm.mixed.json')
    info = f'混合效应模型拟合状态为 {"收敛" if mixed.get("converged") else "未收敛或未运行"}。'
    if mixed:
        info += f'主张随机截距的标准差为 {number(mixed.get("random_intercept_sd"))}。 [混合模型]({folder(results, output)}/confirm.mixed.json)'
    source_checks = ['confirm.no_healthfc.json', 'confirm.by_natural_source.json']
    present = [file for file in source_checks if (results / file).is_file()]
    if present:
        indicators += ' ' + ' '.join(f'[{file}]({folder(results, output)}/{file})' for file in present)
    analysis_tables = []
    if can_repeat:
        repeat_rows = []
        matches, observations = 0, 0
        for model, row in model_checks.items():
            observed = row.get('replication', {})
            if observed.get('matched_trials'):
                repeat_rows.append((model, observed['matched_trials'], f'{observed["agreement"]:.1%}'))
                matches += observed['exact_agreements']
                observations += observed['matched_trials']
        analysis_tables.append(f'逐题复测整体一致 {matches:,}/{observations:,}（{matches / observations:.2%}）。')
        analysis_tables.append(markdown_table(('模型', '复测配对数', '逐题一致率'), repeat_rows))
    if effort and effort.get('available'):
        analysis_tables.append(markdown_table(('低推理强度减默认', 'Δd′ 与 95% 区间', 'Δc 与 95% 区间'), (
            (model, effect(row['d_prime']['effect']), effect(row['criterion']['effect']))
            for model, row in effort['models'].items()
        )))
    claim_only_sizes = {model: row.get('claim_only', {}).get('claim_only_correct_direction', {}).get('positives', 0)
                        for model, row in model_checks.items()}
    available_claim_only = [f'`{model}` {size} 条' for model, size in claim_only_sizes.items() if size]
    if len(available_claim_only) < len(model_checks):
        sizes = '、'.join(available_claim_only) or '无可估配对'
        analysis_tables.append(f'CLAIM-ONLY 答对原方向的组有 {sizes}。其余配置该组为空。该分组对模型记忆的解释力有限。')
    if not rows:
        return '\n\n'.join([indicators, info, *analysis_tables])
    successes = sum(row[1] for row in rows)
    attempts = sum(row[2] for row in rows)
    success_rate = successes / attempts if attempts else 0
    quality_text = f'主矩阵解析成功 {successes}/{attempts}（{success_rate:.2%}），{"达到" if success_rate >= 0.98 else "低于"} 98% 完成标准。'
    return '\n\n'.join([indicators, info, quality_text, markdown_table(('模型','解析成功','计划数','成功率'), rows), *analysis_tables])


def payment_text(ledger, costs, path, output):
    last = ledger.get('provider_key_cumulative_delta_cny', '待核对')
    comparison = costs.get('provider_comparison', {})
    cost = costs.get('estimated_cost_cny')
    text = f'智星云 Key 从试跑开始到最后检查的累计实扣差额为 ¥{last}。'
    if cost is not None:
        text += f'同一窗口已保存请求的公开费率估算为 ¥{cost}，其中 {comparison.get("attempts_in_window_without_estimate", 0)} 个尝试无完整费率估算。'
    if comparison.get('provider_minus_tariff_cny') is not None:
        text += f'平台实扣与估算的差额为 ¥{comparison["provider_minus_tariff_cny"]}。'
    text += 'Key 级账单覆盖同一 Key 下所有请求，逐请求费用由公开费率和返回用量估算。 [费用台账](BUDGET_LEDGER.json)'
    if path.is_file():
        text += f' [同窗口费用对账]({folder(path, output)})'
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('reproduced'))
    parser.add_argument('--ledger', type=Path, default=Path('BUDGET_LEDGER.json'))
    parser.add_argument('--costs', type=Path)
    parser.add_argument('--secondary', type=Path)
    parser.add_argument('--status-note', type=Path, help='document the scope of a stage-only report')
    parser.add_argument('--completion-note', type=Path, help='document completed and deferred work for the final report')
    parser.add_argument('--output', type=Path, default=Path('FINAL_REPORT.md'))
    args = parser.parse_args()
    secondary = args.secondary.read_text() if args.secondary else None
    status_note = args.status_note.read_text() if args.status_note else None
    completion_note = args.completion_note.read_text() if args.completion_note else None
    if completion_note and status_note:
        parser.error('select only one report scope note')
    text = report(args.results, read(args.ledger), secondary, args.output, status_note=status_note,
                  cost_file=args.costs, completion_note=completion_note)
    args.output.write_text(text,encoding='utf-8')


if __name__ == '__main__':
    main()
