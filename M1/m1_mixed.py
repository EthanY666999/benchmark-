"""Fit the binomial claim random-intercept model on the primary evidence pairs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from m1_data import NEI, jsonl


def grouped_counts(rows):
    pairs = defaultdict(dict)
    for row in rows:
        if row['condition'] not in ('FULL', 'OMIT-NEI') or row['repeat'] or row['prompt_variant'] != 'base':
            continue
        pair = pairs[row['model'], row['dataset'], row['item_id']]
        if row['condition'] in pair:
            raise ValueError('Duplicate model/item condition in mixed-model input')
        pair[row['condition']] = row
    matched = [(key, pair) for key, pair in pairs.items() if pair.keys() == {'FULL', 'OMIT-NEI'}]
    models = sorted({model for (model, _, _), _ in matched})
    clusters = sorted({pair['FULL']['cluster_id'] for _, pair in matched})
    if len(models) < 2 or len(clusters) < 2:
        raise ValueError('At least two models and two claim clusters are needed')
    model_index = {name: index for index, name in enumerate(models)}
    claim_index = {name: index for index, name in enumerate(clusters)}
    totals = np.zeros((len(clusters), len(models), 2))
    hits = np.zeros_like(totals)
    for (model, _, _), pair in matched:
        cluster = pair['FULL']['cluster_id']
        if pair['OMIT-NEI']['cluster_id'] != cluster:
            raise ValueError('A paired FULL and OMIT row have different claim groups')
        for state, condition in enumerate(('FULL', 'OMIT-NEI')):
            cell = claim_index[cluster], model_index[model], state
            totals[cell] += 1
            hits[cell] += pair[condition]['verdict'] == NEI
    return models, hits, totals


def fit_mixed(rows, *, nodes=24):
    models, hits, totals = grouped_counts(rows)
    shape = totals.shape
    hits = hits.reshape(shape[0], -1)
    totals = totals.reshape(shape[0], -1)
    failures = totals - hits
    x, w = hermgauss(nodes)
    grid = np.sqrt(2) * x
    log_weights = np.log(w / np.sqrt(np.pi))

    def objective(parameters):
        fixed = parameters[:-1]
        offsets = np.exp(parameters[-1]) * grid
        eta = fixed[None, :] + offsets[:, None]
        log_p = -np.logaddexp(0, -eta)
        log_not_p = -np.logaddexp(0, eta)
        ll = hits @ log_p.T + failures @ log_not_p.T + log_weights
        normalizer = logsumexp(ll, axis=1)
        posterior = np.exp(ll - normalizer[:, None])
        expected_hits = posterior.T @ hits
        expected_totals = posterior.T @ totals
        gradient = expected_hits - expected_totals * expit(eta)
        return -normalizer.sum(), -np.r_[gradient.sum(axis=0), (gradient.sum(axis=1) * offsets).sum()]

    start = np.r_[np.log((hits.sum(axis=0) + 0.5) / (failures.sum(axis=0) + 0.5)), -0.5]
    bounds = [(None, None)] * (len(start) - 1) + [(-10, 3)]
    fit = minimize(objective, start, jac=True, method='L-BFGS-B', bounds=bounds,
                   options={'maxiter': 500, 'ftol': 1e-12, 'gtol': 1e-7})
    report = {
        'converged': bool(fit.success),
        'message': str(fit.message),
        'claim_clusters': shape[0],
        'paired_observations': int(totals.sum()),
        'quadrature_nodes': nodes,
        'random_intercept_sd': float(np.exp(fit.x[-1])),
        'boundary_variance': bool(abs(fit.x[-1] - bounds[-1][0]) < 1e-5 or abs(fit.x[-1] - bounds[-1][1]) < 1e-5),
        'reference_model': models[0],
        'models': {},
    }
    if not fit.success:
        return report

    fixed_count = len(start) - 1
    step = 1e-4
    gradients = []
    for direction in np.eye(len(start)):
        plus = objective(fit.x + step * direction)[1]
        minus = objective(fit.x - step * direction)[1]
        gradients.append((plus - minus) / (2 * step))
    hessian = np.asarray(gradients)
    hessian = (hessian + hessian.T) / 2
    if report['boundary_variance']:
        hessian = hessian[:fixed_count, :fixed_count]
    reliable_information = bool(np.linalg.eigvalsh(hessian).min() > 1e-7)
    report['finite_positive_information'] = reliable_information
    covariance = np.linalg.inv(hessian)[:fixed_count, :fixed_count] if reliable_information else None

    def contrast(weights):
        estimate = float(weights @ fit.x[:-1])
        result = {'estimate': estimate, 'ci95_wald': None}
        if covariance is not None:
            error = float(np.sqrt(max(weights @ covariance @ weights, 0)))
            result['ci95_wald'] = [estimate - 1.959964 * error, estimate + 1.959964 * error]
        return result

    reference = np.zeros(fixed_count)
    reference[0:2] = [-1, 1]
    for index, model in enumerate(models):
        delta = np.zeros(fixed_count)
        delta[2 * index:2 * index + 2] = [-1, 1]
        report['models'][model] = {
            'full_fixed_log_odds': float(fit.x[2 * index]),
            'omit_nei_fixed_log_odds': float(fit.x[2 * index + 1]),
            'omit_minus_full_log_odds': contrast(delta),
            'interaction_vs_reference_log_odds': contrast(delta - reference),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scored_file', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--nodes', type=int, default=24)
    args = parser.parse_args()
    result = fit_mixed(jsonl(args.scored_file), nodes=args.nodes)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
