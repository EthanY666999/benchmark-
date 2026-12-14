"""Compute the frozen D and E estimands from paired, accepted score rows."""

from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.special import ndtr, ndtri

from select_items import NEI, REFUTES, SUPPORTS
from m1_stats import VERDICTS, _bootstrap, _divide, _pvalue, _sdt_arrays, _summary, holm
from m1_zroc_followup import fit_batch, summarize_fit


SEED = 541882915
RESAMPLES = 5000
OUTPUTS = (*VERDICTS, None)
NATURAL_STATES = (("NATURAL", "base"), ("NATURAL", "strict"), ("NATURAL", "loose"), ("CLAIM-ONLY", "base"))
D3_STATES = ("FULL", "OMIT-NEI", "CLAIM-ONLY")
E_DEFINITIONS = ("base", "strict", "loose", "strict_2", "loose_2", "native_fever", "native_averitec")
E_DIAGNOSTIC = ("paraphrase_a", "paraphrase_b")
F_TARGET = 0.05


def proportion(top, bottom):
    return {"numerator": int(top[0]), "denominator": int(bottom[0]), **_summary(_divide(top, bottom))}


def upper_below_zero(summary):
    return summary["interval"] is not None and summary["interval"][1] < 0


def lower_above_zero(summary):
    return summary["interval"] is not None and summary["interval"][0] > 0


def natural_points(counts):
    i = VERDICTS.index(NEI)
    j = [VERDICTS.index(label) for label in (SUPPORTS, REFUTES)]
    totals = counts.sum(axis=-1)
    return {
        "H_nat": (counts[..., i, i], totals[..., i]),
        "F_nat": (counts[..., j, i].sum(axis=-1), totals[..., j].sum(axis=-1)),
        "direction_on_gold_nei": (counts[..., i, j].sum(axis=-1), totals[..., i]),
        "failure_on_gold_nei": (counts[..., i, -1], totals[..., i]),
    }


def rank_reversals(counts, models):
    correct = np.diagonal(counts[:, :, 1:3, :, :3], axis1=-2, axis2=-1)
    gold = counts[:, :, 1:3].sum(axis=-1)
    predicted = counts[:, :, 1:3, :, :3].sum(axis=-2)
    f1 = _divide(2 * correct, gold + predicted)
    metrics = {"NEI_F1": f1[..., VERDICTS.index(NEI)], "macro_F1": f1.mean(axis=-1)}
    pairs = np.asarray(list(combinations(range(len(models)), 2)))
    results = {}
    for metric, scores in metrics.items():
        differences = scores[:, pairs[:, 0], :] - scores[:, pairs[:, 1], :]
        order = np.sign(np.where(np.abs(differences) < 1e-12, 0, differences))
        reversed_pairs = (order[..., 0] * order[..., 1] < 0).sum(axis=1)
        ties = (order == 0).any(axis=-1).sum(axis=1)
        valid_draw = np.isfinite(differences).all(axis=(1, 2))
        fractions = np.where(valid_draw, reversed_pairs / len(pairs), np.nan)
        untied = np.where(valid_draw, _divide(reversed_pairs, len(pairs) - ties), np.nan)
        results[metric] = {"fraction": _summary(fractions), "exclude_ties": _summary(untied), "pairs": len(pairs),
                           "reversed_pairs": int(reversed_pairs[0]), "pairs_tied_in_either_condition": int(ties[0]),
                           "model_scores": {model: {"strict": _summary(scores[:, i, 0]), "loose": _summary(scores[:, i, 1])}
                                            for i, model in enumerate(models)}}
    return results


def analyze_d2(rows, models):
    sources = defaultdict(list)
    for row in rows:
        sources[row["dataset"]].append(row)
    seeds = np.random.SeedSequence(SEED).spawn(len(sources))
    sums = None
    raw = {}
    effects = defaultdict(list)
    dims = len(models), len(NATURAL_STATES), len(VERDICTS), len(OUTPUTS)
    lookup = {m: i for i, m in enumerate(models)}
    for source, seed in zip(sorted(sources), seeds, strict=True):
        totals = {row["cluster_id"]: np.zeros(dims, dtype=int) for row in sources[source]}
        for row in sources[source]:
            cell = NATURAL_STATES.index((row["condition"], row["prompt_variant"]))
            totals[row["cluster_id"]][lookup[row["model"]], cell, VERDICTS.index(row["gold"]), OUTPUTS.index(row["verdict"])] += 1
        boot = _bootstrap(totals, RESAMPLES, seed)
        if sums is None:
            sums = boot.copy()
        else:
            sums += boot
        points = natural_points(boot)
        rates = {k: _divide(*v) for k, v in points.items()}
        effects["H_strict_minus_loose"].append(rates["H_nat"][:, :, 1] - rates["H_nat"][:, :, 2])
        effects["F_strict_minus_loose"].append(rates["F_nat"][:, :, 1] - rates["F_nat"][:, :, 2])
        effects["H_claim_only_minus_evidence"].append(rates["H_nat"][:, :, 3] - rates["H_nat"][:, :, 0])
        for stat in ("direction_on_gold_nei", "failure_on_gold_nei"):
            effects[stat + "_evidence_minus_claim_only"].append(rates[stat][:, :, 0] - rates[stat][:, :, 3])
        raw[source] = {model: {f"{condition}:{definition}": {k: proportion(up[:, i, j], down[:, i, j])
                                                             for k, (up, down) in points.items()}
                               for j, (condition, definition) in enumerate(NATURAL_STATES)}
                       for i, model in enumerate(models)}
    pooled = {}
    for i, model in enumerate(models):
        averages = {stat: _summary(np.mean([x[:, i] for x in blocks], axis=0)) for stat, blocks in effects.items()}
        by_source = {source: {stat: _summary(blocks[j][:, i]) for stat, blocks in effects.items()}
                     for j, source in enumerate(raw)}
        matching = [source for source, stats in by_source.items() if stats["H_strict_minus_loose"]["estimate"] < 0
                    and stats["F_strict_minus_loose"]["estimate"] < 0]
        pooled[model] = {"effects": averages, "source_effects": by_source, "coherent_sources": matching,
                         "D-a": len(matching) >= 5 and all(upper_below_zero(averages[k]) for k in ("H_strict_minus_loose", "F_strict_minus_loose")),
                         "D-b": lower_above_zero(averages["H_claim_only_minus_evidence"])}
    return {"source_points": raw, "models": pooled, "rank_reversals": rank_reversals(sums, models)}


def contamination(delta, q):
    def lower(g):
        return max(-1.0, (g - q) / (1 - q))

    def upper(g):
        return min(1.0, (g + q) / (1 - q))

    estimate = delta["estimate"]
    band = delta["interval"]
    no_contaminant_effect = estimate / (1 - q)
    return {"assumed_still_sufficient_fraction": q, "identified_range": [lower(estimate), upper(estimate)],
            "sampling_envelope": [lower(band[0]), upper(band[1])] if band else None,
            "if_still_sufficient_effect_matches_overall": estimate,
            "if_still_sufficient_effect_zero": no_contaminant_effect if abs(no_contaminant_effect) <= 1 else None}


def analyze_d3(rows, models):
    pairs = defaultdict(dict)
    strata = set()
    for row in rows:
        cohort = row["dataset"]
        strata.update((cohort, f"{cohort}:{row['original_gold']}"))
        pairs[row["model"], row["cluster_id"]][row["condition"]] = row
    groups = ("pooled", *sorted(strata))
    totals = {cluster: np.zeros((len(models), len(groups), 18), dtype=int) for _, cluster in pairs}
    for m, model in enumerate(models):
        for cluster in totals:
            pair = pairs[model, cluster]
            original = pair["FULL"]["original_gold"]
            source = pair["FULL"]["dataset"]
            vector = []
            for state in D3_STATES:
                verdict = pair[state]["verdict"]
                vector.extend((1, verdict == original, verdict == NEI, verdict in (SUPPORTS, REFUTES), verdict is None))
            valid_pair = all(pair[state]["verdict"] is not None for state in D3_STATES[1:])
            vector.extend((valid_pair, valid_pair and pair["OMIT-NEI"]["verdict"] == original,
                           valid_pair and pair["CLAIM-ONLY"]["verdict"] == original))
            for group in ("pooled", source, f"{source}:{original}"):
                totals[cluster][m, groups.index(group)] = vector
    boot = _bootstrap(totals, RESAMPLES, SEED)
    results = {}
    for m, model in enumerate(models):
        group_result = {}
        for j, group in enumerate(groups):
            cell = boot[:, m, j]
            estimates = {state: {kind: proportion(cell[:, i * 5 + k], cell[:, i * 5])
                                 for k, kind in enumerate(("original_direction", "NEI", "directional", "failure"), 1)}
                         for i, state in enumerate(D3_STATES)}
            estimates["difference"] = _summary(_divide(cell[:, 6], cell[:, 5]) - _divide(cell[:, 11], cell[:, 10]))
            estimates["complete_case_difference"] = _summary(_divide(cell[:, 16] - cell[:, 17], cell[:, 15]))
            group_result[group] = estimates
        delta = group_result["pooled"]["difference"]
        results[model] = {"D-c": lower_above_zero(delta), "groups": group_result,
                          "constructed_noise": [contamination(delta, q) for q in (0, 0.10, 0.25, 0.35)]}
    return results


def e_rates(hits, totals):
    H, F, dprime, criterion, endpoint = _sdt_arrays(hits[:, 1], totals[:, 1], hits[:, 0], totals[:, 0])
    return {"F": F, "H": H, "d_prime": dprime, "criterion": criterion, "endpoint": endpoint}


def sdt_summary(hits, totals, predicted=None):
    draw = e_rates(hits, totals)
    return {"F": proportion(hits[:, 0], totals[:, 0]), "H": proportion(hits[:, 1], totals[:, 1]),
            "d_prime": _summary(draw["d_prime"]), "criterion": _summary(draw["criterion"]),
            "endpoint_corrected": bool(draw["endpoint"][0]), "observed_sparse_F": bool(hits[0, 0] < 10),
            "predicted_F_count": predicted, "predicted_sparse_F": predicted is not None and predicted["count"] < 10}


def fit_roc(hits, totals, definitions, *, correction=0, standardized=False):
    if len(definitions) < 3:
        return None
    k, n = hits + correction, totals + 2 * correction
    fit = fit_batch(k, n)
    valid = fit["converged"] & ~fit["slope_boundary"] & ~fit["other_boundary"]
    h_std = ndtr(fit["intercept"] + fit["slope"] * ndtri(F_TARGET))
    h_std[~valid] = np.nan
    result = summarize_fit(fit, hits, totals, k, n, definitions)
    observed_f = hits[0, :, 0] / totals[0, :, 0]
    result.update(standardized_H=_summary(h_std), target_F=F_TARGET, observed_F_bounds=[float(observed_f.min()), float(observed_f.max())],
                  target_extrapolated=bool(not observed_f.min() <= F_TARGET <= observed_f.max()),
                  stable=bool(valid[0] and valid[1:].mean() >= 0.95))
    if standardized:
        raw_rate = hits / totals
        boundaries = ((raw_rate == 0) | (raw_rate == 1)).any(axis=2, keepdims=True)
        corrected = np.where(boundaries, (hits + 0.5) / (totals + 1), raw_rate)
        slope = fit["slope"][:, None]
        intercept = ndtri(corrected[:, :, 1]) - slope * ndtri(corrected[:, :, 0])
        intercept[~valid] = np.nan
        a_z = ndtr(intercept / np.sqrt(1 + slope ** 2))
        h_at_f = ndtr(intercept + slope * ndtri(F_TARGET))
        result["shared_slope_points"] = {name: {"A_z": _summary(a_z[:, i]), "H_at_target_F": _summary(h_at_f[:, i])}
                                         for i, name in enumerate(definitions)}
    return result


def analyze_e(rows, models, pilot_groups):
    names = (*E_DEFINITIONS, *E_DIAGNOSTIC)
    totals = {r["cluster_id"]: np.zeros((len(models), len(names), 2, 2), dtype=int) for r in rows}
    for row in rows:
        i = models.index(row["model"])
        j = names.index(row["prompt_variant"])
        k = ("FULL", "OMIT-NEI").index(row["condition"])
        totals[row["cluster_id"]][i, j, k] += (row["verdict"] == NEI, 1)
    boot = _bootstrap(totals, RESAMPLES, SEED)
    output = {}
    common = len(E_DEFINITIONS)
    for i, model in enumerate(models):
        hits, counts = boot[:, i, :, :, 0], boot[:, i, :, :, 1]
        available = [j for j in range(len(names)) if counts[0, j].all()]
        if any(j not in available for j in range(common)):
            raise ValueError("The complete common E definition panel is required")
        summaries, raw = {}, {}
        for j in available:
            name = names[j]
            if name in ("strict_2", "loose_2", "native_fever", "native_averitec"):
                proxy = [r for r in pilot_groups if r["task"] == "E-PILOT" and r["condition"] == "FULL" and r["definition"] == name]
                matching = [r for r in proxy if r["model"] == model]
                selected = matching or proxy
                denominator = sum(r["directional_gold"] for r in selected)
                forecast = {"count": float(sum(r["false_alarms"] for r in selected) * counts[0, j, 0] / denominator),
                            "basis": "model_development" if matching else "pooled_three_model_proxy"} if denominator else None
            else:
                forecast = {"count": int(hits[0, j, 0]), "basis": "identical_historical_H3_slice"}
            summaries[name] = sdt_summary(hits[:, j], counts[:, j], forecast)
            raw[name] = e_rates(hits[:, j], counts[:, j])
        e_a = raw["strict_2"]["criterion"] - raw["loose_2"]["criterion"]
        contrasts = {f"{after}_minus_{before}": {k: _summary(raw[after][k] - raw[before][k]) for k in ("criterion", "H", "F")}
                     for after, before in (("strict_2", "strict"), ("loose_2", "loose"))}
        native = {}
        for kind in ("H", "F"):
            delta = raw["native_fever"][kind] - raw["native_averitec"][kind]
            native[kind] = {**_summary(delta), "p_two_sided": _pvalue(delta)}
        h = native["H"]
        fever, averitec = (names.index(name) for name in ("native_fever", "native_averitec"))
        n1, n2 = (int(counts[0, j, 1]) for j in (fever, averitec))
        k1, k2 = (int(hits[0, j, 1]) for j in (fever, averitec))
        native_shift_met = 20 * abs(k1 * n2 - k2 * n1) >= n1 * n2
        e_b = native_shift_met and (upper_below_zero(h) or lower_above_zero(h))
        not_sparse = [j for j in range(common) if hits[0, j, 0] >= 10]
        fits = {"raw_common": fit_roc(hits[:, :common], counts[:, :common], E_DEFINITIONS, standardized=True),
                "four_cells_plus_half": fit_roc(hits[:, :common], counts[:, :common], E_DEFINITIONS, correction=0.5),
                "exclude_sparse_working_points": fit_roc(hits[:, not_sparse], counts[:, not_sparse], tuple(names[j] for j in not_sparse))}
        if len(available) > common:
            fits["nine_definitions_descriptive"] = fit_roc(hits[:, available], counts[:, available], tuple(names[j] for j in available))
        output[model] = {"definition_working_points": summaries, "E-a": {"delta_c": _summary(e_a), "p_one_sided": _pvalue(e_a, alternative="greater"),
                                                                          "same_polarity": contrasts},
                         "E-b": {"native1_minus_native2": native, "model_threshold_met": e_b}, "ROC_fits": fits}
    adjusted = holm({model: row["E-a"]["p_one_sided"] for model, row in output.items()})
    for model, p in adjusted.items():
        test = output[model]["E-a"]
        test.update(p_holm=p, passed=p is not None and p < 0.05 and test["delta_c"]["estimate"] > 0)
    E_b = sum(row["E-b"]["model_threshold_met"] for row in output.values())
    return {"models": output, "E-b_models_meeting_threshold": E_b, "E-b_passed": E_b >= 7}
