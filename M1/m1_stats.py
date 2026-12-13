"""Recompute M1 estimates from scored JSONL locally.

The JSONL must contain a row for every scheduled trial, including failed trials
with a null verdict. Pass only the frozen confirmatory panels in this input.
Dependencies: numpy 2.0.2, scipy 1.13.1 (known-compatible versions).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata


SUPPORTS, REFUTES, NEI = "SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"
VERDICTS = (SUPPORTS, REFUTES, NEI)
CONDITIONS = ("FULL", "OMIT-NEI", "OMIT-EI", "CLAIM-ONLY", "NATURAL")
VARIANTS = ("base", "strict", "loose", "paraphrase_a", "paraphrase_b")
DIRECTIONS = (SUPPORTS, REFUTES)
PAIR_CONDITIONS = ("FULL", "OMIT-NEI")
PARAPHRASE_COMPARISONS = (
    ("paraphrase_a_minus_b", "paraphrase_a", "paraphrase_b"),
    ("paraphrase_a_minus_base", "paraphrase_a", "base"),
    ("paraphrase_b_minus_base", "paraphrase_b", "base"),
)
PREDICTION_INDEX = {value: index for index, value in enumerate((*VERDICTS, None))}
DEFAULT_SEED = 20261213
HOLM_FAMILY = (
    "H1_delta",
    "H3_criterion_strict_gt_loose",
    "H3_discrimination_strict_loose_equivalence",
    "H3_criterion_paraphrase_equivalence",
    "H3_discrimination_paraphrase_equivalence",
)


class StatsError(ValueError):
    """Malformed scored rows or analysis settings."""


def _divide(numerator, denominator):
    top, bottom = np.broadcast_arrays(numerator, denominator)
    return np.divide(top, bottom, out=np.full(top.shape, np.nan), where=bottom != 0)


def _number(value):
    return float(value) if math.isfinite(value) else None


def _sdt_arrays(hits, positives, false_alarms, negatives):
    raw_h = _divide(hits, positives)
    raw_f = _divide(false_alarms, negatives)
    corrected = (raw_h == 0) | (raw_h == 1) | (raw_f == 0) | (raw_f == 1)
    h = np.where(corrected & (positives > 0), (hits + 0.5) / (positives + 1), raw_h)
    f = np.where(corrected & (negatives > 0), (false_alarms + 0.5) / (negatives + 1), raw_f)
    z_h, z_f = ndtri(h), ndtri(f)
    return raw_h, raw_f, z_h - z_f, -0.5 * (z_h + z_f), corrected


def sdt(hits, positives, false_alarms, negatives):
    """Return raw rates and SDT estimates, with 0.5 added to all four cells if needed."""
    if not (0 <= hits <= positives and 0 <= false_alarms <= negatives):
        raise StatsError("SDT successes must be between zero and their denominator")
    h, f, d_prime, criterion, corrected = _sdt_arrays(
        np.asarray(hits), np.asarray(positives), np.asarray(false_alarms), np.asarray(negatives)
    )
    return {
        "hits": int(hits), "positives": int(positives),
        "false_alarms": int(false_alarms), "negatives": int(negatives),
        "hit_rate": _number(h), "false_alarm_rate": _number(f),
        "d_prime": _number(d_prime), "criterion": _number(criterion),
        "loglinear_corrected": bool(corrected and positives and negatives),
    }


def _index(rows):
    """Index trials and verify that shared item metadata agree across model calls."""
    trials, request_ids, item_metadata = {}, set(), {}
    for row in rows:
        text_fields = ("request_id", "model", "item_id", "cluster_id", "dataset")
        if not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key] for key in text_fields
        ):
            raise StatsError("every row needs nonempty request, model, item, cluster and dataset IDs")
        request_id = row["request_id"]
        if request_id in request_ids:
            raise StatsError(f"duplicate request_id {request_id}")
        request_ids.add(request_id)
        if (
            row.get("condition") not in CONDITIONS or row.get("prompt_variant") not in VARIANTS
            or type(row.get("repeat")) is not int or row["repeat"] not in (0, 1)
            or "verdict" not in row or row["verdict"] not in (*VERDICTS, None)
            or row.get("gold") not in VERDICTS
            or row.get("original_gold") not in (*VERDICTS, None)
            or (row.get("source_page") is not None and not isinstance(row["source_page"], str))
        ):
            raise StatsError(f"invalid scored row for request_id {request_id}")
        if row["condition"] == "OMIT-NEI" and row["gold"] != NEI:
            raise StatsError(f"OMIT-NEI gold must be NOT_ENOUGH_INFO for request_id {request_id}")
        if row["condition"] in ("FULL", "OMIT-EI") and row["gold"] not in DIRECTIONS:
            raise StatsError(f"sufficient evidence must have a directional gold for request_id {request_id}")
        item = row["dataset"], row["item_id"], row["condition"], row["prompt_variant"]
        metadata = row["cluster_id"], row.get("source_page"), row["gold"], row.get("original_gold")
        if item_metadata.setdefault(item, metadata) != metadata:
            raise StatsError(f"inconsistent item metadata for request_id {request_id}")
        key = (*item, row["model"], row["repeat"])
        if key in trials:
            raise StatsError(f"duplicate scored condition for request_id {request_id}")
        trials[key] = row
    return trials


def _common_panel(trials, models, condition, variant="base"):
    panels = defaultdict(dict)
    for (dataset, item, state, prompt, model, repeat), row in trials.items():
        if state == condition and prompt == variant and model in models and repeat == 0:
            panels[(dataset, item)][model] = row
    return {key: [panel[model] for model in models] for key, panel in sorted(panels.items())
            if len(panel) == len(models)}


def _bootstrap(totals, resamples, seed):
    """First output is observed counts, followed by shared cluster resamples."""
    if not totals:
        raise StatsError("bootstrap requires at least one cluster")
    matrix = np.stack([totals[key] for key in sorted(totals)])
    n_clusters = len(matrix)
    flat = matrix.reshape(n_clusters, -1)
    observed = flat.sum(axis=0)
    draws = np.empty((resamples + 1, flat.shape[1]))
    draws[0] = observed
    if n_clusters < 2:
        draws[1:] = np.nan
    else:
        rng = np.random.default_rng(seed)
        weights = np.full(n_clusters, 1 / n_clusters)
        for start in range(1, resamples + 1, 128):
            stop = min(start + 128, resamples + 1)
            multiplicity = rng.multinomial(n_clusters, weights, size=stop - start).astype(np.float64)
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                block = multiplicity @ flat
            if not np.isfinite(block).all():
                raise StatsError("non-finite cluster bootstrap counts")
            draws[start:stop] = block
    return draws.reshape((-1, *matrix.shape[1:]))


def _summary(estimates, alpha=0.05):
    point, draws = _number(estimates[0]), estimates[1:]
    draws = draws[np.isfinite(draws)]
    interval = None if point is None or len(draws) < 2 else [
        float(value) for value in np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    ]
    return {"estimate": point, "interval": interval, "bootstrap_usable": len(draws)}


def _pvalue(estimates, null=0.0, alternative="two-sided"):
    point = _number(estimates[0])
    draws = estimates[1:][np.isfinite(estimates[1:])]
    if point is None or len(draws) < 2:
        return None
    centered = draws - point
    observed = point - null
    upper = (np.count_nonzero(centered >= observed) + 1) / (len(draws) + 1)
    lower = (np.count_nonzero(centered <= observed) + 1) / (len(draws) + 1)
    if alternative == "greater":
        return float(upper)
    if alternative == "less":
        return float(lower)
    return float(min(1.0, 2 * min(lower, upper)))


def holm(p_values):
    """Adjust the preplanned family size including any unestimable tests."""
    ordered = sorted(p_values, key=lambda key: 2 if p_values[key] is None else p_values[key])
    adjusted, previous = {}, 0.0
    for index, key in enumerate(ordered):
        value = p_values[key]
        if value is None:
            adjusted[key] = None
        else:
            previous = min(1.0, max(previous, (len(ordered) - index) * value))
            adjusted[key] = float(previous)
    return adjusted


def _correlation(x, y):
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    return _divide(np.sum(x * y, axis=1), np.sqrt(np.sum(x * x, axis=1) * np.sum(y * y, axis=1)))


def _spearman(x, y):
    return _correlation(rankdata(x, axis=1, nan_policy="propagate"),
                        rankdata(y, axis=1, nan_policy="propagate"))


def _rank_comparison(x, y, alpha):
    left, right = np.triu_indices(x.shape[1], 1)
    valid = np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1)
    x_order, y_order = np.sign(x[:, left] - x[:, right]), np.sign(y[:, left] - y[:, right])
    pairs = len(left)
    direction_product = x_order * y_order
    concordant = np.sum(direction_product > 0, axis=1)
    inversions = np.sum(direction_product < 0, axis=1)
    comparable = concordant + inversions
    n_not_tied_x = np.sum(x_order != 0, axis=1)
    n_not_tied_y = np.sum(y_order != 0, axis=1)
    tau = _divide(concordant - inversions, np.sqrt(n_not_tied_x * n_not_tied_y))
    x_first = x == np.max(x, axis=1, keepdims=True)
    y_first = y == np.max(y, axis=1, keepdims=True)
    changed = np.any(x_first != y_first, axis=1)
    return {
        "pair_count": pairs,
        "comparable_pair_count": int(comparable[0]) if valid[0] else None,
        "kendall_tau_b": _summary(np.where(valid, tau, np.nan), alpha),
        "inversion_count": _summary(np.where(valid, inversions, np.nan), alpha),
        "inversion_fraction_all_pairs": _summary(np.where(valid, _divide(inversions, pairs), np.nan), alpha),
        "inversion_fraction_untied_pairs": _summary(np.where(valid, _divide(inversions, comparable), np.nan), alpha),
        "first_place_set_changed": bool(changed[0]) if valid[0] else None,
        "first_place_set_change_bootstrap_fraction": _number(np.mean(changed[valid][1:])) if valid[0] and valid.sum() > 1 else None,
    }


def _classification(confusion):
    """Compute three-class scores, with invalid predictions in a fourth column."""
    diagonal = np.diagonal(confusion[..., :3], axis1=-2, axis2=-1)
    totals = confusion.sum(axis=-1)
    predicted_totals = confusion[..., :3].sum(axis=-2)
    f1_denominator = totals + predicted_totals
    f1 = np.divide(2 * diagonal, f1_denominator, out=np.zeros(diagonal.shape), where=f1_denominator != 0)
    return (
        _divide(diagonal[..., 2], totals[..., 2]),
        _divide(diagonal.sum(axis=-1), totals.sum(axis=-1)),
        np.where(totals.sum(axis=-1) > 0, f1.mean(axis=-1), np.nan),
    )


def _rankings(trials, models, resamples, seed, alpha, cluster_field, exclude_failures=False,
              invalid_as_binary_error=False):
    full, insufficient = (_common_panel(trials, models, condition) for condition in PAIR_CONDITIONS)
    natural = _common_panel(trials, models, "NATURAL")
    pairs = sorted(full.keys() & insufficient.keys())
    if cluster_field == "source_page":
        pairs = [key for key in pairs if full[key][0].get(cluster_field) and
                 full[key][0][cluster_field] == insufficient[key][0].get(cluster_field)]
        natural = {key: panel for key, panel in natural.items() if panel[0].get(cluster_field)}
    if not pairs or not natural:
        return {"paired_items": len(pairs), "natural_items": len(natural), "available": False}
    datasets = sorted({key[0] for key in natural})
    indices = {value: index for index, value in enumerate(datasets)}
    totals = defaultdict(lambda: np.zeros((len(models), 4 + 12 * len(datasets))))
    for key in pairs:
        left, right = full[key], insufficient[key]
        cluster = left[0][cluster_field]
        if cluster != right[0][cluster_field]:
            raise StatsError(f"unmatched claim cluster in paired item {key}")
        for model_index, (row_full, row_nei) in enumerate(zip(left, right)):
            block = totals[cluster][model_index]
            if row_nei["verdict"] is not None or not exclude_failures:
                block[0] += row_nei["verdict"] == NEI
                block[1] += 1
            if row_full["verdict"] is not None or not exclude_failures:
                block[2] += row_full["verdict"] == NEI or (invalid_as_binary_error and row_full["verdict"] is None)
                block[3] += 1
    for (dataset, _), panel in natural.items():
        cluster = panel[0][cluster_field]
        for model_index, row in enumerate(panel):
            if row["verdict"] is None and exclude_failures:
                continue
            gold_index = PREDICTION_INDEX[row["gold"]]
            prediction_index = PREDICTION_INDEX[row["verdict"]]
            totals[cluster][model_index, 4 + 12 * indices[dataset] + 4 * gold_index + prediction_index] += 1
    counts = _bootstrap(totals, resamples, seed)
    arrays = [counts[..., index] for index in range(4)]
    h, f, d_prime, criterion, _ = _sdt_arrays(*arrays)
    confusion = counts[..., 4:].reshape((-1, len(models), len(datasets), 3, 4))
    by_dataset = _classification(confusion)
    recall, accuracy, macro_f1 = [metric.mean(axis=2) for metric in by_dataset]
    pooled = _classification(confusion.sum(axis=2))
    rho_c, rho_d = _spearman(recall, criterion), _spearman(recall, d_prime)
    delta = np.abs(rho_c) - np.abs(rho_d)
    model_stats = {}
    for index, model in enumerate(models):
        model_stats[model] = {
            **sdt(*(array[0, index] for array in arrays)),
            "intervals": {name: _summary(metric[:, index], alpha) for name, metric in (
                ("hit_rate", h), ("false_alarm_rate", f), ("d_prime", d_prime), ("criterion", criterion),
                ("natural_recall", recall), ("natural_accuracy", accuracy), ("natural_macro_f1", macro_f1),
            )},
            "natural_confusion_by_dataset": {dataset: confusion[0, index, data_index].astype(int).tolist()
                                             for data_index, dataset in enumerate(datasets)},
            "natural_scores_by_dataset": {dataset: {name: _number(values[0, index, data_index])
                                                       for name, values in zip(("recall", "accuracy", "macro_f1"), by_dataset)}
                                          for data_index, dataset in enumerate(datasets)},
            "natural_pooled": {name: _number(values[0, index]) for name, values in
                               zip(("recall", "accuracy", "macro_f1"), pooled)},
        }
    rank_metrics = {"d_prime": d_prime, "accuracy": accuracy, "macro_f1": macro_f1}
    ranking_tables = {
        name: None if not np.isfinite(matrix[0]).all() else
        [{"model": models[index], "score": float(matrix[0, index])} for index in
         sorted(range(len(models)), key=lambda index: (-matrix[0, index], models[index]))]
        for name, matrix in rank_metrics.items()
    }
    return {
        "available": True, "clusters": len(totals), "paired_items": len(pairs),
        "natural_items": len(natural), "natural_datasets": datasets,
        "natural_counts_by_dataset_and_gold": {dataset: dict(Counter(
            panel[0]["gold"] for key, panel in natural.items() if key[0] == dataset
        )) for dataset in datasets},
        "natural_metric_weighting": "unweighted mean of dataset-level scores",
        "confusion_predictions": list(VERDICTS) + [None],
        "models": model_stats,
        "H1": {
            "rho_recall_criterion": _summary(rho_c, alpha),
            "rho_recall_discrimination": _summary(rho_d, alpha),
            "absolute_correlation_difference": _summary(delta, alpha),
            "p_unadjusted": _pvalue(delta),
        },
        "H4": {
            "rankings": ranking_tables,
            "d_prime_vs_accuracy": _rank_comparison(d_prime, accuracy, alpha),
            "d_prime_vs_macro_f1": _rank_comparison(d_prime, macro_f1, alpha),
            "accuracy_vs_macro_f1": _rank_comparison(accuracy, macro_f1, alpha),
            "pooled_metric_sensitivity": {
                "d_prime_vs_accuracy": _rank_comparison(d_prime, pooled[1], alpha),
                "d_prime_vs_macro_f1": _rank_comparison(d_prime, pooled[2], alpha),
                "accuracy_vs_macro_f1": _rank_comparison(pooled[1], pooled[2], alpha),
            },
        },
    }


def _direction_summary(counts, alpha):
    support, refute, nei, invalid, kept, eligible, eligible_directional, eligible_invalid = counts.T
    errors = support + refute + invalid
    directional = support + refute
    all_trials = errors + nei
    asymmetry = _divide(support - refute, directional)
    effect = {
        "trials": int(all_trials[0]), "directional_errors": int(directional[0]),
        "parse_failures": int(invalid[0]), "nei": int(nei[0]),
        "support_errors": int(support[0]), "refute_errors": int(refute[0]),
        "support_share_of_directional_errors": _summary(_divide(support, directional), alpha),
        "refute_share_of_directional_errors": _summary(_divide(refute, directional), alpha),
        "support_share_of_all_errors": _summary(_divide(support, errors), alpha),
        "refute_share_of_all_errors": _summary(_divide(refute, errors), alpha),
        "asymmetry_support_minus_refute": _summary(asymmetry, alpha),
        "p_two_sided": _pvalue(asymmetry),
    }
    if eligible[0] > 0:
        effect["original_direction_label_available"] = int(eligible[0])
        effect["original_label_retention_among_directional_errors"] = _summary(_divide(kept, eligible_directional), alpha)
        effect["original_label_retention_among_all_trials"] = _summary(_divide(kept, eligible), alpha)
        effect["original_label_retention_excluding_parse_failures"] = _summary(_divide(kept, eligible - eligible_invalid), alpha)
    return effect


def _h2(rows, models, resamples, seed, alpha):
    insufficient = [row for row in rows if row["repeat"] == 0 and row["prompt_variant"] == "base"
                    and row["model"] in models and row["gold"] == NEI
                    and row["condition"] in ("NATURAL", "OMIT-NEI")]
    if not insufficient:
        return {}
    strata = sorted({(row["condition"], row.get("original_gold") or "UNSPECIFIED")
                     for row in insufficient} | {(row["condition"], "ALL") for row in insufficient})
    model_index = {key: index for index, key in enumerate(models)}
    strata_index = {key: index for index, key in enumerate(strata)}
    totals = defaultdict(lambda: np.zeros((len(models), len(strata), 8)))
    for row in insufficient:
        model = model_index[row["model"]]
        prediction = PREDICTION_INDEX[row["verdict"]]
        matrix = totals[row["cluster_id"]]
        for original in (row.get("original_gold") or "UNSPECIFIED", "ALL"):
            stratum = strata_index[(row["condition"], original)]
            matrix[model, stratum, prediction] += 1
            if row.get("original_gold") in DIRECTIONS:
                matrix[model, stratum, 4:] += (row["verdict"] == row["original_gold"], 1,
                                              row["verdict"] in DIRECTIONS, row["verdict"] is None)
    counts = _bootstrap(totals, resamples, seed)
    pooled = counts.sum(axis=1)
    outputs = {}
    for index, (condition, original) in enumerate(strata):
        outputs.setdefault(condition, {})[original] = {
            "pooled": _direction_summary(pooled[:, index], alpha),
            "by_model": {model: _direction_summary(counts[:, model_id, index], alpha)
                         for model_id, model in enumerate(models) if counts[0, model_id, index].sum()},
        }
    primary = outputs.get("OMIT-NEI", {}).get("ALL", {}).get("pooled", {})
    p = primary.get("p_two_sided")
    bound = primary.get("asymmetry_support_minus_refute", {}).get("interval")
    conclusion = "成立" if p is not None and p < alpha and bound and bound[0] * bound[1] > 0 else "无法判断"
    return {"primary_conclusion": conclusion, "weighting": "model requests pooled within each stratum",
            "strata": outputs}


def _equivalence(estimates, margin, alpha):
    p_above_lower = _pvalue(estimates, -margin, "greater")
    p_below_upper = _pvalue(estimates, margin, "less")
    return {
        "effect": _summary(estimates, alpha),
        "equivalence_interval_unadjusted": _summary(estimates, 2 * alpha)["interval"],
        "p_unadjusted_tost": None if None in (p_above_lower, p_below_upper) else max(p_above_lower, p_below_upper),
    }


def _all_models_p(per_model_values):
    values = list(per_model_values)
    return None if not values or any(value is None for value in values) else max(values)


def _prompt_comparison(trials, models, left_variant, right_variant, resamples, seed, margin, alpha,
                       exclude_failures=False, right_trials=None, labels=None, invalid_as_binary_error=False,
                       required_variants=()):
    if right_trials is None:
        right_trials = trials
    labels = labels or (left_variant, right_variant)
    panels = [_common_panel(index, models, condition, variant)
              for index, variant in ((trials, left_variant), (right_trials, right_variant))
              for condition in PAIR_CONDITIONS]
    required_panels = [_common_panel(trials, models, condition, variant) for variant in required_variants
                       if variant not in (left_variant, right_variant) for condition in PAIR_CONDITIONS]
    pairs = sorted(set.intersection(*(set(panel) for panel in panels + required_panels)))
    if not pairs:
        return {"paired_items": 0, "available": False}
    totals = defaultdict(lambda: np.zeros((len(models), 2, 4)))
    for key in pairs:
        rows = [panel[key] for panel in panels + required_panels]
        cluster = rows[0][0]["cluster_id"]
        if any(row[0]["cluster_id"] != cluster for row in rows):
            raise StatsError(f"unmatched prompt-comparison cluster in item {key}")
        matrix = totals[cluster]
        for model_index, matched_rows in enumerate(zip(*rows)):
            left_full, left_nei, right_full, right_nei = matched_rows[:4]
            if exclude_failures and any(row["verdict"] is None for row in matched_rows):
                continue
            for index, (full, nei) in enumerate(((left_full, left_nei), (right_full, right_nei))):
                false_alarm = full["verdict"] == NEI or (invalid_as_binary_error and full["verdict"] is None)
                matrix[model_index, index] += (nei["verdict"] == NEI, 1, false_alarm, 1)
    counts = _bootstrap(totals, resamples, seed)
    _, _, d_prime, criterion, _ = _sdt_arrays(*(counts[..., index] for index in range(4)))
    delta_d = d_prime[..., 0] - d_prime[..., 1]
    delta_c = criterion[..., 0] - criterion[..., 1]
    estimates = {}
    for index, model in enumerate(models):
        estimates[model] = {
            "paired_items_in_denominator": int(counts[0, index, 0, 1]),
            "d_prime": _equivalence(delta_d[:, index], margin, alpha),
            "criterion": _equivalence(delta_c[:, index], margin, alpha),
            "p_criterion_greater": _pvalue(delta_c[:, index], alternative="greater"),
            "variants": {variant: sdt(*counts[0, index, variant_index]) for variant_index, variant in
                         enumerate(labels)},
        }
    return {
        "available": True, "left_variant": labels[0], "right_variant": labels[1],
        "paired_items": len(pairs), "clusters": len(totals), "models": estimates,
        "equal_model_mean": {"d_prime": _summary(delta_d.mean(axis=1), alpha),
                             "criterion": _summary(delta_c.mean(axis=1), alpha)},
        "p_criterion_greater_all_models": _all_models_p(row["p_criterion_greater"] for row in estimates.values()),
        "p_criterion_equivalence_all_models": _all_models_p(row["criterion"]["p_unadjusted_tost"] for row in estimates.values()),
        "p_d_prime_equivalence_all_models": _all_models_p(row["d_prime"]["p_unadjusted_tost"] for row in estimates.values()),
    }


def _paraphrase_comparisons(trials, models, resamples, seed, margin, alpha, **options):
    return {name: _prompt_comparison(trials, models, left, right, resamples, seed, margin, alpha,
                                     required_variants=("base", "paraphrase_a", "paraphrase_b"), **options)
            for name, left, right in PARAPHRASE_COMPARISONS}


def _h3_reference(trials, models, resamples, seed, alpha):
    panels = [_common_panel(trials, models, condition, variant)
              for variant in VARIANTS for condition in PAIR_CONDITIONS]
    items = set.intersection(*(set(panel) for panel in panels))
    if not items:
        return {"paired_items": 0, "available": False}
    totals = defaultdict(lambda: np.zeros((len(models), 4)))
    full, insufficient = panels[:2]
    for key in sorted(items):
        group = full[key][0]["cluster_id"]
        block = totals[group]
        for index, (row_full, row_nei) in enumerate(zip(full[key], insufficient[key])):
            block[index] += (row_nei["verdict"] == NEI, 1, row_full["verdict"] == NEI, 1)
    counts = _bootstrap(totals, resamples, seed)
    h, f, d_prime, criterion, _ = _sdt_arrays(*(counts[..., index] for index in range(4)))
    return {
        "available": True, "paired_items": len(items), "clusters": len(totals),
        "models": {model: {**sdt(*counts[0, index]), "intervals": {
            name: _summary(array[:, index], alpha) for name, array in
            (("hit_rate", h), ("false_alarm_rate", f), ("d_prime", d_prime), ("criterion", criterion))
        }} for index, model in enumerate(models)},
    }


def _condition_counts(rows):
    return {"n": len(rows), "not_enough": sum(row["verdict"] == NEI for row in rows),
            "parse_failures": sum(row["verdict"] is None for row in rows),
            "not_enough_rate": sum(row["verdict"] == NEI for row in rows) / len(rows) if rows else None}


def _raw_pairs(full, insufficient):
    return sdt(sum(row["verdict"] == NEI for row in insufficient), len(insufficient),
               sum(row["verdict"] == NEI for row in full), len(full))


def _pilot_criterion_spread(trials, models, resamples, seed, alpha):
    full, insufficient = (_common_panel(trials, models, condition) for condition in PAIR_CONDITIONS)
    pairs = sorted(full.keys() & insufficient.keys())
    if not pairs or len(models) < 2:
        return {"paired_items": len(pairs), "available": False}
    totals = defaultdict(lambda: np.zeros((len(models), 4)))
    for key in pairs:
        cluster = full[key][0]["cluster_id"]
        if cluster != insufficient[key][0]["cluster_id"]:
            raise StatsError(f"unmatched claim cluster in pilot item {key}")
        matrix = totals[cluster]
        for index, (row_full, row_nei) in enumerate(zip(full[key], insufficient[key])):
            matrix[index] += (row_nei["verdict"] == NEI, 1, row_full["verdict"] == NEI, 1)
    counts = _bootstrap(totals, resamples, seed)
    _, _, _, criterion, _ = _sdt_arrays(*(counts[..., index] for index in range(4)))
    ordered = sorted(range(len(models)), key=lambda index: (criterion[0, index], models[index]))
    lowest, highest = ordered[0], ordered[-1]
    return {
        "available": True, "paired_items": len(pairs), "clusters": len(totals),
        "highest_model": models[highest], "lowest_model": models[lowest],
        "highest_minus_lowest": _summary(criterion[:, highest] - criterion[:, lowest], alpha),
        "criterion_by_model": {model: _summary(criterion[:, index], alpha) for index, model in enumerate(models)},
        "bootstrap_pair_rule": "fix the two observed extreme model identities for every shared claim draw",
    }


def pilot_summary(rows, *, resamples=5000, seed=DEFAULT_SEED, alpha=0.05):
    """Report pre-gate outcomes from pilot-only scored rows."""
    rows = list(rows)
    trials = _index(rows)
    pilots = defaultdict(list)
    for row in rows:
        if row["repeat"] == 0 and row["prompt_variant"] == "base":
            pilots[row["model"]].append(row)
    summary = {}
    for model, model_trials in sorted(pilots.items()):
        by_state = {state: [row for row in model_trials if row["condition"] == state] for state in CONDITIONS}
        full = {(row["dataset"], row["item_id"]): row for row in by_state["FULL"]}
        nei = {(row["dataset"], row["item_id"]): row for row in by_state["OMIT-NEI"]}
        pairs = sorted(full.keys() & nei.keys())
        totals = defaultdict(lambda: np.zeros(4))
        for left_index, state in enumerate(("OMIT-NEI", "OMIT-EI")):
            for row in by_state[state]:
                counts = totals[row["cluster_id"]]
                counts[2 * left_index] += row["verdict"] == NEI
                counts[2 * left_index + 1] += 1
        difference = None
        if totals:
            draws = _bootstrap(totals, resamples, seed)
            delta = _divide(draws[:, 0], draws[:, 1]) - _divide(draws[:, 2], draws[:, 3])
            difference = _summary(delta, alpha)
        summary[model] = {
            "conditions": {state: _condition_counts(selected) for state, selected in by_state.items()},
            "sdt_paired": _raw_pairs([full[key] for key in pairs], [nei[key] for key in pairs]),
            "omit_nei_minus_omit_ei_rate": difference,
        }
    return {"models": summary, "attempted_trials": len(rows),
            "criterion_spread": _pilot_criterion_spread(trials, sorted(summary), resamples, seed + 1, alpha),
            "parsed_trials": sum(row["verdict"] is not None for row in rows)}


def _robustness(rows, models):
    results = {}
    for model in models:
        base = [row for row in rows if row["model"] == model and row["repeat"] == 0 and row["prompt_variant"] == "base"]
        repeat = [row for row in rows if row["model"] == model and row["repeat"] == 1 and row["prompt_variant"] == "base"]
        states = {condition: {(row["dataset"], row["item_id"]): row
                              for row in base if row["condition"] == condition} for condition in CONDITIONS}
        full, omit, claims = (states[state] for state in ("FULL", "OMIT-NEI", "CLAIM-ONLY"))
        insufficient_pairs = full.keys() & omit.keys()
        claim_verdicts = defaultdict(set)
        for row in claims.values():
            claim_verdicts[(row["dataset"], row["cluster_id"])].add(row["verdict"])
        grouped = defaultdict(list)
        for key in sorted(insufficient_pairs):
            row = full[key]
            observed = claim_verdicts.get((row["dataset"], row["cluster_id"]), set())
            if key in claims:
                grouped["claim_only_correct_direction" if claims[key]["verdict"] == row["gold"]
                        else "claim_only_other_or_failed"].append(key)
            elif len(observed) == 1:
                grouped["claim_only_correct_direction" if row["gold"] in observed
                        else "claim_only_other_or_failed"].append(key)
            else:
                grouped["claim_only_unavailable_or_ambiguous"].append(key)
        by_dataset = {dataset: sorted(key for key in insufficient_pairs if key[0] == dataset)
                      for dataset in sorted({key[0] for key in insufficient_pairs})}
        placebo = states["OMIT-EI"]
        matched_placebo = full.keys() & placebo.keys()
        matched_repeat = [(states[row["condition"]][(row["dataset"], row["item_id"])], row) for row in repeat
                          if (row["dataset"], row["item_id"]) in states[row["condition"]]]
        comparable = [(a, b) for a, b in matched_repeat if a["verdict"] is not None and b["verdict"] is not None]
        n_equal = sum(a["verdict"] == b["verdict"] for a, b in comparable)
        results[model] = {
            "claim_only": {key: _raw_pairs([full[item] for item in grouped[key]],
                                            [omit[item] for item in grouped[key]]) for key in (
                "claim_only_correct_direction", "claim_only_other_or_failed", "claim_only_unavailable_or_ambiguous"
            )},
            "by_dataset": {key: _raw_pairs([full[item] for item in items], [omit[item] for item in items])
                           for key, items in by_dataset.items()},
            "placebo": {"omit_ei": _condition_counts([placebo[key] for key in matched_placebo]),
                        "paired_full": _condition_counts([full[key] for key in matched_placebo]),
                        "omit_nei": _condition_counts([omit[key] for key in insufficient_pairs])},
            "replication": {"matched_trials": len(matched_repeat), "paired_valid_trials": len(comparable),
                            "exact_agreements": n_equal,
                            "agreement": n_equal / len(matched_repeat) if matched_repeat else None,
                            "agreement_excluding_parse_failures": n_equal / len(comparable) if comparable else None},
        }
    return results


def _h1_conclusion(ranking, adjusted, alpha):
    if not ranking["available"]:
        return "无法判断"
    effect = ranking["H1"]["absolute_correlation_difference"]
    inversions = ranking["H4"]["d_prime_vs_accuracy"]["inversion_fraction_all_pairs"]
    interval, rank_interval = effect["interval"], inversions["interval"]
    if adjusted is not None and adjusted < alpha and interval and interval[0] > 0 and (
        inversions["estimate"] is not None and inversions["estimate"] >= 0.2
    ):
        return "成立"
    if (interval and interval[1] <= 0 and adjusted is not None and adjusted < alpha) or (
        rank_interval and rank_interval[1] < 0.2
    ):
        return "不成立"
    return "无法判断"


def _h3_conclusion(strict, paraphrases, adjusted, margin, alpha):
    if not strict["available"] or not all(comparison["available"] for comparison in paraphrases.values()):
        return "无法判断"
    direction_intervals = [row["criterion"]["effect"]["interval"] for row in strict["models"].values()]
    equivalence_intervals = [row["d_prime"]["equivalence_interval_unadjusted"]
                             for row in strict["models"].values()]
    for comparison in paraphrases.values():
        for row in comparison["models"].values():
            equivalence_intervals += [row[metric]["equivalence_interval_unadjusted"] for metric in ("criterion", "d_prime")]
    if all(adjusted[key] is not None and adjusted[key] < alpha for key in HOLM_FAMILY[1:]) and all(
        interval and interval[0] > 0 for interval in direction_intervals
    ) and all(interval and -margin < interval[0] and interval[1] < margin for interval in equivalence_intervals):
        return "成立"
    if any(interval and interval[1] < 0 for interval in direction_intervals) or any(
        interval and (interval[1] < -margin or interval[0] > margin) for interval in equivalence_intervals
    ):
        return "不成立"
    return "无法判断"


def _parse_quality(rows, models):
    attempts = Counter(row["model"] for row in rows)
    parses = Counter(row["model"] for row in rows if row["verdict"] is not None)
    return {model: {"attempted_trials": attempts[model], "valid_trials": parses[model],
                    "success_rate": parses[model] / attempts[model] if attempts[model] else None}
            for model in models}


def analyze(rows, *, resamples=5000, seed=DEFAULT_SEED, equivalence_margin=0.2, alpha=0.05, models=None,
            effort_rows=None):
    """Run frozen-panel inference and preserve model sets for all comparisons."""
    if type(resamples) is not int or resamples < 2 or not 0 < alpha < 0.5 or not equivalence_margin > 0:
        raise StatsError("invalid analysis settings")
    rows = list(rows)
    trials = _index(rows)
    models = list(models) if models is not None else sorted({row["model"] for row in rows})
    if not models or len(set(models)) != len(models):
        raise StatsError("model configurations must be nonempty and distinct")
    selection = set(models)
    rows = [row for row in rows if row["model"] in selection]
    block_rows = defaultdict(list)
    for row in rows:
        block_rows[row.get("block") or "unspecified"].append(row)
    primary = _rankings(trials, models, resamples, seed, alpha, "cluster_id")
    strict = _prompt_comparison(trials, models, "strict", "loose", resamples, seed + 1, equivalence_margin, alpha)
    paraphrases = _paraphrase_comparisons(trials, models, resamples, seed + 2, equivalence_margin, alpha)
    p_values = dict(zip(HOLM_FAMILY, (
        primary.get("H1", {}).get("p_unadjusted"),
        strict.get("p_criterion_greater_all_models"), strict.get("p_d_prime_equivalence_all_models"),
        _all_models_p(comparison.get("p_criterion_equivalence_all_models") for comparison in paraphrases.values()),
        _all_models_p(comparison.get("p_d_prime_equivalence_all_models") for comparison in paraphrases.values()),
    )))
    adjusted = holm(p_values)
    effort = None
    if effort_rows is not None:
        effort_rows = list(effort_rows)
        effort_trials = _index(effort_rows)
        tested_models = sorted(selection & {row["model"] for row in effort_rows})
        if tested_models:
            effort = _prompt_comparison(effort_trials, tested_models, "base", "base", resamples, seed + 6,
                                        equivalence_margin, alpha, right_trials=trials,
                                        labels=("alternative_effort", "baseline_effort"))
    return {
        "seed": seed, "bootstrap_count": resamples, "alpha": alpha,
        "equivalence_margin": equivalence_margin, "configuration_ids": models,
        "coverage_and_ranking_panel": "item-level intersection across selected models; paired FULL/OMIT-NEI",
        "parse_policy": "null invalid, never an NEI hit or a correct class prediction",
        "parse_quality": _parse_quality(rows, models),
        "parse_quality_by_block": {block: _parse_quality(selected, models) for block, selected in sorted(block_rows.items())},
        "confirmatory_p_values": {key: {"unadjusted": value, "holm_adjusted": adjusted[key]}
                                  for key, value in p_values.items()},
        "primary": primary,
        "H1_conclusion": _h1_conclusion(primary, adjusted["H1_delta"], alpha),
        "H2": _h2(rows, models, resamples, seed + 3, alpha),
        "H3": {"conclusion": _h3_conclusion(strict, paraphrases, adjusted, equivalence_margin, alpha),
                "strict_minus_loose": strict, **paraphrases,
                "base_prompt_on_common_h3_items": _h3_reference(trials, models, resamples, seed + 5, alpha)},
        "sensitivity": {
            "alternative_reasoning_effort_minus_baseline": effort,
            "by_source_page": _rankings(trials, models, resamples, seed + 4, alpha, "source_page"),
            "parse_failures_as_wrong_sdt": {
                "rule": "invalid OMIT-NEI is a miss; invalid FULL is a false alarm for binary scoring",
                "ranking": _rankings(trials, models, resamples, seed, alpha, "cluster_id", invalid_as_binary_error=True),
                "strict_minus_loose": _prompt_comparison(trials, models, "strict", "loose", resamples, seed + 1,
                                                        equivalence_margin, alpha, invalid_as_binary_error=True),
                **_paraphrase_comparisons(trials, models, resamples, seed + 2, equivalence_margin, alpha,
                                          invalid_as_binary_error=True),
            },
            "excluding_parse_failures": {
                "ranking": _rankings(trials, models, resamples, seed, alpha, "cluster_id", exclude_failures=True),
                "strict_minus_loose": _prompt_comparison(trials, models, "strict", "loose", resamples, seed + 1,
                                                        equivalence_margin, alpha, exclude_failures=True),
                **_paraphrase_comparisons(trials, models, resamples, seed + 2, equivalence_margin, alpha,
                                          exclude_failures=True),
            },
        },
        "robustness_point_estimates": _robustness(rows, models),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scored", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("confirm", "pilot"), default="confirm")
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--model", action="append", dest="models")
    parser.add_argument("--effort", "--effort-scored", dest="effort_scored", type=Path,
                        help="separate scored alternative-reasoning-effort plan")
    args = parser.parse_args(argv)
    inputs = args.scored + ([args.effort_scored] if args.effort_scored else [])
    if args.output and any(path.resolve() == args.output.resolve() for path in inputs):
        parser.error("output must differ from the scored inputs")
    if args.effort_scored and args.mode == "pilot":
        parser.error("--effort-scored is for confirmatory sensitivity analysis")
    try:
        rows = [json.loads(line) for path in args.scored for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        if args.mode == "pilot":
            result = pilot_summary(rows, resamples=args.resamples, seed=args.seed)
        else:
            effort_rows = None if not args.effort_scored else [json.loads(line) for line in
                           args.effort_scored.read_text(encoding="utf-8").splitlines() if line.strip()]
            result = analyze(rows, resamples=args.resamples, seed=args.seed, equivalence_margin=args.margin,
                             models=args.models, effort_rows=effort_rows)
        formatted = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(formatted, encoding="utf-8")
        else:
            print(formatted, end="")
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        parser.exit(1, f"offline analysis failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
