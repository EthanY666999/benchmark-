"""Render the M1 offline follow-up report and zROC figure from saved results."""

from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtri


BASE = Path('followup_2026_12_14')
VARIANT_NAMES = {
    'raw_five': '原始计数，五点', 'add_0.25': '每格加 0.25', 'add_0.5': '每格加 0.5',
    'add_1': '每格加 1', 'omit_strict': '移去严格工作点', 'exclude_invalid': '剔除无法解析的回答',
}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def local(iso):
    return datetime.fromisoformat(iso).astimezone(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S')


def show(stat, *, scale=1, digits=3, signed=False):
    fmt = f'{"+" if signed else ""}.{digits}f'
    val = stat['estimate']
    if val is None:
        return '不可估计'
    rendered = format(val * scale, fmt)
    if stat['interval'] is None:
        return rendered
    lo, hi = (format(x * scale, fmt) for x in stat['interval'])
    return f'{rendered} [{lo}, {hi}]'


def table(columns, rows):
    entries = [columns, ('---',) * len(columns), *rows]
    return '\n'.join('| ' + ' | '.join(str(x) for x in row) + ' |' for row in entries)


def group(keyed, condition, *, cohort='common_insufficient_paired', model='ALL_MODELS',
          source='ALL_SOURCES', gold='ALL_DIRECTIONS'):
    return keyed[cohort, condition, model, source, gold]


def count_rate(rate):
    return f'{rate["numerator"]}/{rate["denominator"]}（{show(rate, scale=100, digits=2)}%）'


def h2_text(h2):
    keyed = {tuple(r[k] for k in ('cohort', 'condition', 'model', 'source', 'original_gold')): r
             for r in h2['rate_groups']}
    contrasts = next(x['omit_nei_minus_claim_only'] for x in h2['paired_condition_deltas']
                     if (x['model'], x['source'], x['original_gold']) == ('ALL_MODELS', 'ALL_SOURCES', 'ALL_DIRECTIONS'))
    all_claims = group(keyed, 'CLAIM-ONLY', cohort='all_recorded')['rates']['nei_rate']
    dose = h2['dosage']['overall']['slopes_probability_units']
    rows = []
    for model in h2['models']:
        claim = group(keyed, 'CLAIM-ONLY', cohort='all_recorded', model=model)['rates']['nei_rate']
        omit = group(keyed, 'OMIT-NEI', model=model)['rates']
        rows.append((model, count_rate(claim), count_rate(omit['directional_rate']),
                     count_rate(omit['retention_rate_all'])))
    rows.sort(key=lambda row: int(row[2].split('/')[0]), reverse=True)
    stratified = []
    sources = {'sufficient_facts_fever': 'FEVER', 'sufficient_facts_hover': 'HoVer',
               'sufficient_facts_vitaminc': 'VitaminC'}
    for source, label in sources.items():
        for gold in ('SUPPORTS', 'REFUTES'):
            partition = keyed.get(('common_insufficient_paired', 'OMIT-NEI', 'ALL_MODELS', source, gold))
            if partition:
                counts = partition['counts']
                stratified.append((label, gold, counts['supports'], counts['refutes'],
                                   count_rate(partition['rates']['retention_rate_directional'])))
        if label == 'HoVer':
            stratified.append((label, 'REFUTES', '无样本', '无样本', '不可估计'))
    correct = next(x for x in h2['original_direction_equal_source_comparisons']
                   if (x['condition'], x['model'], x['metric']) == ('OMIT-NEI', 'ALL_MODELS', 'support_share_directional'))
    common = group(keyed, 'OMIT-NEI')['counts']
    all_omit = group(keyed, 'OMIT-NEI', cohort='all_recorded')['counts']
    keep = group(keyed, 'OMIT-NEI')['rates']['retention_rate_directional']
    return '\n\n'.join([
        '## 2. H2 · 无证据与余留证据',
        f'全部 CLAIM-ONLY 的 NEI 率为 {count_rate(all_claims)}。六个配置在其样本中均回 NEI，非参数重抽对全为同一个回答的样本会给出退化区间。'
        f'在相同的 650 道人审不足题上，八配置由仅主张改为余留证据后，NEI 率变化 **{show(contrasts["nei_rate"], scale=100, digits=2, signed=True)} 个百分点**。'
        f'在全部配对请求中，答回删减前标签的概率增加 **{show(contrasts["retention_rate_all"], scale=100, digits=2, signed=True)} 个百分点**。',
        '下表的不足题方向率使用同样 650 个条目，排序按人审不足时仍给 SUPPORTS/REFUTES 的比例。该比例衡量证据不足时下方向结论的倾向，单凭输出标签无法核实模型编造了哪些事实。全部请求都进入分母。',
        table(('模型', '全部仅主张 NEI', '公共不足题仍给方向', '公共不足题答回原标签'), rows),
        f'八模型公共面板的支持与反驳错答分别为 **{common["supports"]}** 和 **{common["refutes"]}**，全部覆盖合并时为 {all_omit["supports"]:,} 和 {all_omit["refutes"]:,}，覆盖变动足以反转汇总方向。'
        f'共同题方向性错答中，{count_rate(keep)} 保持原标签。在同时有两种原标签的 FEVER 与 VitaminC 内做方向对照并等权汇总，原支持组给出支持的比例比原反驳组高 {show(correct["difference_equal_weighted_across_sources"], scale=100, digits=2, signed=True)} 个百分点。HoVer 的反驳层不可估计。',
        table(('来源', '原人标', '误答支持', '误答反驳', '方向性错答中答回原标签'), stratified),
        '### 剂量效应',
        f'在八配置等权的同题面板中，控制来源、原标签和作者删减类型的交叉固定效应，同时纳入删除词数和余留比例。'
        f'**余留比例每高 10 个百分点**，NEI 率变化 {show(dose["nei_rate"]["joint_predictors"]["retained_fraction_per_10pp"], scale=100, digits=2, signed=True)} 个百分点，'
        f'答回原方向的概率变化 {show(dose["retention_rate_all"]["joint_predictors"]["retained_fraction_per_10pp"], scale=100, digits=2, signed=True)} 个百分点。'
        f'单独的删除词数在共同模型中的 NEI 斜率为 {show(dose["nei_rate"]["joint_predictors"]["log2_one_plus_deleted_words"], scale=100, digits=2, signed=True)} 个百分点，区间跨零。剂量来自既有删减设计，可以报告关联。',
        '[H2 完整分层与计数](H2_RESULTS.md) · [所有区间](h2_followup.json) · [逐题原始行号和字词计数](h2_dosage_items.csv) · [H2 计算规则](H2_PREANALYSIS.md)',
    ])


def zroc_text(z, original):
    gate = z['gate']
    base = gate['raw_five']
    rows = []
    anchors = []
    for row in z['models']:
        raw = row['fits']['raw_five']
        strict = next(x for x in raw['working_points'] if x['prompt'] == 'strict')
        omission = row['fits']['omit_strict']['slope']
        rows.append((row['model'], f'{strict["F_count"]}/{strict["F_total"]}', show(raw['slope']),
                     show(raw['d_a']), show(raw['a_z']), show(omission)))
        anchor = row['conditional_TOST']['raw']
        correction = row['conditional_TOST']['add_0.5']
        anchors.append((row['model'], show(anchor['anchor']['slope']),
                        f'{anchor["anchor"]["bootstrap_all_parameters_interior_success_rate"]:.1%}',
                        '可估计' if anchor['interpretable'] else '不可解读',
                        '可估计' if correction['interpretable'] else '不可解读'))
    strict_effect = original['H3']['strict_minus_loose']['equal_model_mean']
    residuals = [r['fits']['raw_five']['max_absolute_raw_probability_residual'] for r in z['models']]
    f_counts = [p['F_count'] for r in z['models'] for p in r['fits']['raw_five']['working_points'] if p['prompt'] == 'strict']
    positive = sum(r['fits']['raw_five']['slope']['estimate'] > 1 for r in z['models'])
    gate_rows = [(VARIANT_NAMES[k], v['usable_models'], f'{v["n_above"]}/8', v['branch']) for k, v in gate.items()]
    assumed_slopes = [(b, f'{len(passes)}/8') for b, passes in z['fixed_slope_equivalence_holm_passes'].items()]
    return '\n\n'.join([
        '## 1. zROC · 按封存规则走主线 ' + z['branch'],
        f'原始五点拟合中，斜率点估计大于 1 的配置有 **{positive}/8**，按主张聚类的 95% 区间下限大于 1 的配置有 **{base["n_above"]}/8**，低于预先设定的 6/8 门槛。'
        f'原 M1 的严格减宽松仍给出 Δc {show(strict_effect["criterion"], signed=True)} 和单个工作点的 Δd′ {show(strict_effect["d_prime"], signed=True)}（95% 区间）。'
        '因此 B 的稳妥表述是定义同时改变了判据和观测到的单点 d′。潜在辨别力是否改变没有得到确认。',
        '在共享的双正态曲线上，`d′ = a + (b − 1) × z(F)`。严格定义的 F 降低时，`b > 1` 本身就能让单点 d′ 下降，即使共同曲线的 d_a 固定。这是一种与点估计相容的解释。',
        f'正式估计在 400 个匹配主张上对 FULL 和 OMIT-NEI 各措辞的原始二项计数最大化双正态边际复合似然。'
        f'所有模型共同在主张层重抽 {z["bootstrap_replicates"]:,} 次，拟合参数与区间保留在 JSON 中。'
        f'主拟合的各模型最大原始概率残差介于 {min(residuals):.4f} 和 {max(residuals):.4f}。小残差说明拟合与这几组观测相容，共享潜在 ROC 仍是一项模型假设。',
        table(('模型', '严格 FULL 虚报', '原始五点斜率 [95%]', '共同 d_a [95%]', '拟合 A_z [95%]', '删严格点斜率 [95%]'), rows),
        '![按模型展示五个工作点和双正态拟合](zroc_fitted_working_points.png)',
        '### 地板效应与分流敏感性',
        f'严格定义的真实虚报范围是 **{min(f_counts)}–{max(f_counts)}/400**。以下比较使用封存时相同的六模型门槛。修正会影响单个配置的判定，全部版本仍走 B。',
        table(('拟合', '斜率区间可用于分流的配置', '95% 下限 > 1', '分流'), gate_rows),
        '### 严格与宽松的 d_a 等价',
        '每种措辞仅有一个工作点，因此不能分别估计严格和宽松各自的方差及 ROC。五点共同模型本身假定一个 d_a，不能把该拟合当作等价的证据。校准版 TOST 只用原义和两种等义改写估计参照斜率，再把同一斜率用于严格与宽松。',
        table(('模型', '三参照点斜率 [95%]', '参照重抽内部解率', '原始计数条件 TOST', '每格加 0.5 条件 TOST'), anchors),
        '两种校准均无配置通过参照识别规则。这个结果与参照工作点过近及边界拟合有关。六种固定斜率的加 0.5 敏感性均无配置在 Holm 后建立 ±0.2 等价。没有建立等价也不足以证明严格与宽松具有不同的潜在辨别力。',
        table(('预设固定参照斜率', '通过 Holm 等价检验的模型'), assumed_slopes),
        '[zROC 完整工作点、每配置区间和固定斜率 TOST](zroc_results.json)',
    ])


def figure(z):
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    models = z['models']
    colors = {'base': '#126782', 'strict': '#be4a2f', 'loose': '#1a805f',
              'paraphrase_a': '#825aa7', 'paraphrase_b': '#b78613'}
    symbols = dict(zip(colors, ('o', 's', '^', 'D', 'P')))
    labels = dict(zip(colors, ('Original', 'Strict', 'Loose', 'Paraphrase A', 'Paraphrase B')))
    layout, axes = plt.subplots(2, 4, figsize=(13, 6.5), sharex=True, sharey=True)
    for index, (ax, model) in enumerate(zip(axes.flat, models)):
        fit = model['fits']['raw_five']
        points = fit['working_points']
        x = np.clip(ndtri([p['F'] for p in points]), -8, 8)
        y = np.clip(ndtri([p['H'] for p in points]), -8, 8)
        slope = fit['slope']['estimate']
        bounds = fit['slope']['interval']
        xx = np.linspace(x.min() - 0.08, x.max() + 0.08, 100)
        ax.plot(xx, fit['intercept'] + slope * xx, color='#18364b', lw=1.4, zorder=2)
        for xj, yj, point in zip(x, y, points):
            prompt = point['prompt']
            ax.scatter(xj, yj, marker=symbols[prompt], s=36, c=colors[prompt], label=labels[prompt],
                       edgecolors='white', linewidths=0.65, zorder=3)
        ax.set_title(model['model'], loc='left', fontweight='bold', fontsize=10)
        ax.text(.045, .93, f'b = {slope:.2f} [{bounds[0]:.2f}, {bounds[1]:.2f}]', ha='left', va='top', transform=ax.transAxes)
        ax.grid(color='#dce4e8', lw=.6)
        if index % 4 == 0:
            ax.set_ylabel('z(H)')
        if index >= 4:
            ax.set_xlabel('z(F)')
    handles, names = axes.flat[0].get_legend_handles_labels()
    layout.legend(handles, names, loc='lower center', bbox_to_anchor=(0.5, 0.035), ncol=5, frameon=False)
    layout.suptitle('Observed NEI working points and fitted binormal zROC', fontweight='bold', fontsize=14)
    layout.subplots_adjust(bottom=.16, top=.88, left=.07, right=.985, hspace=.31, wspace=.16)
    try:
        layout.savefig(BASE / 'zroc_fitted_working_points.png', dpi=300, facecolor='white')
    finally:
        plt.close(layout)


def main():
    z, h2 = (read(BASE / file) for file in ('zroc_results.json', 'h2_followup.json'))
    original = read(Path('reproduced/confirm.stats.json'))
    figure(z)
    first_fit = z.get('first_fit_started_at_utc', z['analysis_started_at_utc'])
    heading = f'# M1 三项离线补充核验\n\n拟合规则于北京时间 2026-12-14 01:15:59 写入 `DECISIONS.md` 并留存哈希，地板补充规则于 01:18:51 封存。首次 zROC 拟合于 {local(first_fit)} 开始。本轮费用 ¥0。\n\n[原封存规则](ANALYSIS_RULES.md) · [拟合前补充](ANALYSIS_RULES_ADDENDUM.md)'
    literature = '\n\n'.join([
        '## 3. 相关工作与可写的贡献',
        'FlipAct 已明确指出单点 d′ 会随判据而变。在 QuestBench，作者用固定答案 token 分数扫 ROC，报告 Qwen3-8B 的 zROC 斜率 1.42，蒸馏后单点 d′ 变化 +0.720 而 AUC 变化 −0.0117，后者满足该文的 ±0.02 等价界值。不能把对 FlipAct 的一般度量提醒写成 M1 首次修正。 [FlipAct 附录 D.4，表 33](https://arxiv.org/html/2610.15415v1#A4.SS4)',
        'ISNAD 的两组模型 d′ 都是单一工作点。允许弃答的一组仅用已作答的真伪判决，另一组强制作答。其标题 AUC 和口头置信度风险–覆盖率属于不同分析。由于真假核查与人工判定证据是否充足的检测目标不同，M1 的结果可以提示补做阈值稳健性检查。 [ISNAD 实验 A 复算](https://github.com/alicetinkaya76/isnad-benchmark/blob/v1.0.0/analysis/04g_reanalyze_nt.py#L68-L91) · [强制作答复算](https://github.com/alicetinkaya76/isnad-benchmark/blob/v1.0.0/analysis/04h_robustness_nt.py#L168-L203)',
        '已有研究报告 LLM 正误置信度评估中斜率偏离 1；AgentAbstain 则在各弃答提示下报告单点 d′ 和 c。在已核验的来源中，尚未找到与 M1 的人审三类事实核查和证据不足阳性定义完全相同的非单位 zROC 结论。M1 本次的原始斜率区间也都包含 1。 [Cacioli 的问答分析](https://arxiv.org/html/2603.25112v3#S4.SS2) · [AgentAbstain 附录 G.7](https://arxiv.org/html/2607.10059v2#A7.SS7)',
        'SufficientFacts 已有关键证据删除、仅主张对照和原标签保留观察，NEI-CAP 已做人审的同主张硬 NEI 配对。M1 可以报告更窄的增量：八个现代模型在同一批人审不足题上，相对只给主张，余留文字使回到原 SUP/REF 标签的概率提高；再给出按来源、原方向和余留比例的量化。 [SufficientFacts §6.4](https://aclanthology.org/2022.tacl-1.43.pdf#page=13) · [NEI-CAP 附录 I](https://arxiv.org/html/2605.26663v2#A9)',
        '[文献和脚本逐条核验](RELATED_WORK_FOLLOWUP.md)',
    ])
    footer = '在 M1 根目录运行 `.venv/bin/python m1_zroc_followup.py --workers 4 --output followup_2026_12_14/zroc_replay.json` 可离线复算 zROC。H2 的复算脚本为 `m1_h2_followup.py`。本文仅使用本次 M1 的实验和公开文献。'
    artifact = '\n\n'.join((heading, zroc_text(z, original), h2_text(h2), literature, footer)) + '\n'
    (BASE / 'FOLLOWUP_REPORT.md').write_text(artifact, encoding='utf-8')


if __name__ == '__main__':
    main()
