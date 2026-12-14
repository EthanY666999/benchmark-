"""Fit the frozen M1 zROC follow-up by binormal marginal composite likelihood."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from scipy.special import log_ndtr, ndtr, ndtri, xlogy

from m1_stats import holm


SEED = 2026121401
SAMPLES = 5000
MARGIN = 0.2
V_BOUND = np.log(20.0)
LOW = np.array([-40.0, -V_BOUND, -8.0])
HIGH = -LOW
INV_LOG_2PI = -0.5 * np.log(2 * np.pi)
FIXED_SLOPES = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
VARIANTS = {
    'raw_five': (0, False, False),
    'add_0.25': (0.25, False, False),
    'add_0.5': (0.5, False, False),
    'add_1': (1, False, False),
    'omit_strict': (0, False, True),
    'exclude_invalid': (0, True, False),
}
NORMAL_CELL_NAMES = ('base', 'strict', 'loose', 'paraphrase_a', 'paraphrase_b')
RULES = ('ANALYSIS_RULES', 'ANALYSIS_RULES_ADDENDUM')


def likelihood_terms(z, k, n, curvature=True):
    """Log likelihood, score and positive scalar information for a probit cell."""
    log_p, log_q = log_ndtr(z), log_ndtr(-z)
    log_pdf = INV_LOG_2PI - z * z / 2
    wins = k * np.exp(log_pdf - log_p)
    losses = (n - k) * np.exp(log_pdf - log_q)
    ll = k * log_p + (n - k) * log_q
    score = wins - losses
    if not curvature:
        return ll, score
    info = wins * (z + np.exp(log_pdf - log_p)) + losses * (np.exp(log_pdf - log_q) - z)
    return ll, score, np.maximum(info, 1e-12)


def unpack(theta):
    x = theta[:, 2:]
    b = np.exp(theta[:, 1:2])
    bx = b * x
    return x, b, bx, theta[:, 0:1] + bx


def ll_rows(theta, k, n):
    x, _, _, y = unpack(theta)
    z = np.stack((x, y), axis=-1)
    return (k * log_ndtr(z) + (n - k) * log_ndtr(-z)).sum(axis=(1, 2))


def scores(theta, k, n, curvature=True):
    x, b, bx, y = unpack(theta)
    fn = likelihood_terms(x, k[:, :, 0], n[:, :, 0], curvature)
    sn = likelihood_terms(y, k[:, :, 1], n[:, :, 1], curvature)
    g0, g1 = fn[1], sn[1]
    gradient = np.column_stack((g1.sum(axis=1), (g1 * bx).sum(axis=1), g0 + b * g1))
    if not curvature:
        return (fn[0] + sn[0]).sum(axis=1), gradient
    return gradient, fn[2], sn[2], b, bx, g1


def bounds(count):
    return np.r_[LOW[:2], np.repeat(LOW[2], count)], np.r_[HIGH[:2], np.repeat(HIGH[2], count)]


def projected_gradient(theta, gradient, lower, upper):
    blocked = ((theta <= lower + 1e-7) & (gradient < 0)) | ((theta >= upper - 1e-7) & (gradient > 0))
    return np.where(blocked, 0, gradient)


def initial(k, n):
    # Smoothed rates provide starting values only. The objective uses the specified counts.
    x, y = np.moveaxis(ndtri((k + 0.5) / (n + 1)), -1, 0)
    center = x - x.mean(axis=1, keepdims=True)
    b = (center * (y - y.mean(axis=1, keepdims=True))).sum(axis=1)
    b /= np.maximum((center * center).sum(axis=1), 1e-12)
    b = np.clip(b, 0.051, 19.9)
    return np.column_stack(((y - b[:, None] * x).mean(axis=1), np.log(b), x))


def information_step(grad, w0, w1, b, bx, g1, slope_active):
    # The threshold block is diagonal. Its Schur complement is a weighted
    # two-parameter regression, solved with a centered slope column for stability.
    total = w0 + b * b * w1
    effective = g1 - w1 * b * grad[:, 2:] / total
    weight = w1 * w0 / total
    wsum = np.maximum(weight.sum(axis=1), 1e-12)
    mean = (weight * bx).sum(axis=1) / wsum
    center = bx - mean[:, None]
    v = (effective * center).sum(axis=1) / np.maximum((weight * center ** 2).sum(axis=1), 1e-12)
    v[slope_active] = 0
    a = effective.sum(axis=1) / wsum - mean * v
    x = (grad[:, 2:] - w1 * b * (a[:, None] + bx * v[:, None])) / total
    step = np.column_stack((a, v, x))
    scale = np.maximum(1, np.max(np.abs(step) / np.r_[10, 1.5, np.repeat(4, x.shape[1])], axis=1))
    return step / scale[:, None]


def exact_fit(k, n, start, lower, upper):
    def objective(values):
        ll, grad = scores(values[None, :], k[None, :], n[None, :], False)
        return -ll[0], -grad[0]

    theta, neg_ll, info = fmin_l_bfgs_b(objective, start, bounds=list(zip(lower, upper)),
                                        factr=2e3, pgtol=1e-7, maxiter=400, maxls=50)
    return theta, -neg_ll, info['warnflag'] == 0


def fit_batch(k, n, *, verify_observed=True):
    """Maximize separate likelihoods with Fisher-scoring steps and exact-gradient fallback."""
    lower, upper = bounds(k.shape[1])
    all_theta = np.clip(initial(k, n), lower, upper)
    theta = all_theta.copy()
    likelihood = ll_rows(theta, k, n)
    solved = np.zeros(len(theta), dtype=bool)
    active = np.arange(len(theta))
    for _ in range(50):
        if not len(active):
            break
        points = theta[active]
        grad, w0, w1, b, bx, g1 = scores(points, k[active], n[active])
        projected = projected_gradient(points, grad, lower, upper)
        reached = np.max(np.abs(projected), axis=1) < 3e-5
        solved[active[reached]] = True
        if reached.all():
            break
        use = ~reached
        active = active[use]
        points, grad, w0, w1, b, bx, g1, projected = (
            value[use] for value in (points, grad, w0, w1, b, bx, g1, projected)
        )
        directions = information_step(grad, w0, w1, b, bx, g1,
                                      (projected[:, 1] == 0) & (grad[:, 1] != 0))
        pending = np.arange(len(active))
        accepted = np.zeros(len(active), dtype=bool)
        for shrink in range(18):
            if not len(pending):
                break
            ii = active[pending]
            trial = np.clip(points[pending] + directions[pending] * (0.5 ** shrink), lower, upper)
            value = ll_rows(trial, k[ii], n[ii])
            improves = value >= likelihood[ii] - 5e-12
            theta[ii[improves]] = trial[improves]
            likelihood[ii[improves]] = value[improves]
            accepted[pending[improves]] = True
            pending = pending[~improves]
        active = active[accepted]

    for index in np.flatnonzero(~solved):
        refined, value, ok = exact_fit(k[index], n[index], theta[index], lower, upper)
        if value > likelihood[index] - 1e-9:
            theta[index], likelihood[index] = refined, value
        # The subsequent projected gradient check also verifies the refinement.
        solved[index] = ok

    if k.shape[1] == 3:
        # The three equivalent-wording anchors can occupy nearly the same
        # point. Check the generic fit against a fresh exact-gradient start
        # on every draw so an almost-flat ridge does not lock in the batch fit.
        for index in range(len(k)):
            refined, value, ok = exact_fit(k[index], n[index], all_theta[index], lower, upper)
            if value > likelihood[index] + 1e-10:
                theta[index], likelihood[index], solved[index] = refined, value, ok
        # Box constraints on the intercept can make the optimum land in a
        # very narrow corner. Explicitly profile the nearby slope bounds.
        for endpoint, near in ((lower[1], theta[:, 1] < lower[1] + 0.1),
                               (upper[1], theta[:, 1] > upper[1] - 0.35)):
            near[0] = True
            fixed_lower, fixed_upper = lower.copy(), upper.copy()
            fixed_lower[1] = fixed_upper[1] = endpoint
            for index in np.flatnonzero(near):
                start = np.clip(theta[index], fixed_lower, fixed_upper)
                refined, value, ok = exact_fit(k[index], n[index], start, fixed_lower, fixed_upper)
                if value > likelihood[index] + 1e-10:
                    theta[index], likelihood[index], solved[index] = refined, value, ok

    if verify_observed:
        # A multistart check at the observed point guards against a local maximum.
        initial_z = ndtri((k[0] + 0.5) / (n[0] + 1))
        for b in (0.051, 0.2, 1, 5, 19.9):
            fresh = np.r_[np.mean(initial_z[:, 1] - b * initial_z[:, 0]), np.log(b), initial_z[:, 0]]
            refined, value, ok = exact_fit(k[0], n[0], np.clip(fresh, lower, upper), lower, upper)
            if value > likelihood[0] + 1e-8:
                theta[0], likelihood[0], solved[0] = refined, value, ok
    _, gradient = scores(theta, k, n, False)
    residual_score = np.max(np.abs(projected_gradient(theta, gradient, lower, upper)), axis=1)
    converged = residual_score < 0.002
    slope = np.exp(theta[:, 1])
    d_a = np.sqrt(2.0) * theta[:, 0] / np.sqrt(1 + slope * slope)
    x, _, _, y = unpack(theta)
    return {
        'slope': slope,
        'intercept': theta[:, 0],
        'd_a': d_a,
        'a_z': ndtr(d_a / np.sqrt(2.0)),
        'converged': converged,
        'slope_boundary': np.abs(theta[:, 1]) >= V_BOUND - 1e-5,
        'other_boundary': np.any(np.isclose(np.abs(theta[:, np.r_[0, 2:theta.shape[1]]]),
                                             np.r_[40.0, np.repeat(8.0, k.shape[1])], rtol=0, atol=1e-5), axis=1),
        'projected_score': residual_score,
        'loglik': likelihood,
        'probability': ndtr(np.stack((x, y), axis=-1)),
    }


def as_number(val):
    return float(val) if np.isfinite(val) else None


def interval(values, draws, alpha):
    draws = draws & np.isfinite(values[1:])
    if not draws.any() or not np.isfinite(values[0]):
        return {'estimate': as_number(values[0]), 'interval': None, 'draws': int(draws.sum())}
    return {'estimate': float(values[0]),
            'interval': np.quantile(values[1:][draws], (alpha / 2, 1 - alpha / 2)).tolist(), 'draws': int(draws.sum())}


def model_points(fit, hit, counts, prompts):
    observed = hit / counts
    for index, label in enumerate(prompts):
        f, h = observed[index]
        fz, hz = ndtri((hit[index] + 0.5) / (counts[index] + 1))
        estimated = fit['probability'][0, index]
        yield {
            'prompt': label,
            'F_count': int(hit[index, 0]), 'F_total': int(counts[index, 0]), 'F': float(f),
            'H_count': int(hit[index, 1]), 'H_total': int(counts[index, 1]), 'H': float(h),
            'fitted_F': float(estimated[0]), 'fitted_H': float(estimated[1]),
            'zF_jeffreys_plot': float(fz), 'zH_jeffreys_plot': float(hz),
        }


def summarize_fit(fit, raw_hit, raw_n, used_hit, used_n, prompts):
    ok, boundary = fit['converged'], fit['slope_boundary']
    interior = ok & ~boundary
    metrics = {name: interval(fit[name], ok[1:], 0.05) for name in ('slope', 'd_a', 'a_z')}
    slope_usable = bool(interior[0] and interior[1:].mean() >= 0.95)
    fitted = fit['probability'][0]
    n, k = used_n[0], used_hit[0]
    sat = (xlogy(k, k / n) + xlogy(n - k, (n - k) / n)).sum()
    return {
        **metrics,
        'intercept': float(fit['intercept'][0]),
        'slope_usable_for_gate': slope_usable,
        'fit_converged': bool(ok[0]),
        'fit_slope_boundary': bool(boundary[0]),
        'fit_other_boundary': bool(fit['other_boundary'][0]),
        'bootstrap_convergence_rate': float(ok[1:].mean()),
        'bootstrap_slope_boundary_rate': float(boundary[1:].mean()),
        'bootstrap_interior_success_rate': float(interior[1:].mean()),
        'max_absolute_raw_probability_residual': float(np.abs(fitted - raw_hit[0] / raw_n[0]).max()),
        'deviance_from_saturated_marginals': max(float(2 * (sat - fit['loglik'][0])), 0),
        'working_points': list(model_points(fit, raw_hit[0], raw_n[0], prompts)),
    }


def tost(delta, usable):
    draws = usable & np.isfinite(delta[1:])
    result = interval(delta, draws, 0.1)
    tail = delta[1:][draws]
    if len(tail) and np.isfinite(delta[0]):
        centered = tail - delta[0]
        lower = (np.count_nonzero(centered >= delta[0] + MARGIN) + 1) / (len(tail) + 1)
        upper = (np.count_nonzero(centered <= delta[0] - MARGIN) + 1) / (len(tail) + 1)
        result.update(p_lower=float(lower), p_upper=float(upper), p_tost=float(max(lower, upper)))
    else:
        result.update(p_lower=None, p_upper=None, p_tost=None)
    ci = result['interval']
    result['inside_margin'] = bool(ci and ci[0] > -MARGIN and ci[1] < MARGIN)
    return result


def prompt_contrast(hit, counts, slope, fit_valid):
    b = np.broadcast_to(slope, (len(hit),))
    p = hit / counts
    z = np.clip(ndtri(p), -8.0, 8.0)
    a = z[:, :, 1] - b[:, None] * z[:, :, 0]
    finite = (np.abs(a) <= 40).all(axis=1) & np.isfinite(a).all(axis=1)
    da = np.sqrt(2.0) * a / np.sqrt(1 + b[:, None] ** 2)
    delta = da[:, 0] - da[:, 1]
    delta[~finite] = np.nan
    extreme = np.any((p == 0) | (p == 1), axis=(1, 2))
    equiv = tost(delta, fit_valid[1:] & finite[1:])
    equiv.update(strict_d_a=as_number(da[0, 0]) if finite[0] else None,
                 loose_d_a=as_number(da[0, 1]) if finite[0] else None,
                 point_extreme=bool(extreme[0]), bootstrap_extreme_rate=float(extreme[1:].mean()),
                 bootstrap_parameter_valid_rate=float(finite[1:].mean()))
    return equiv


def calibrated_analysis(k, n, *, correction):
    anchor = [0, 3, 4]
    k2, n2 = k + correction, n + 2 * correction
    fit = fit_batch(k2[:, anchor], n2[:, anchor])
    reference = summarize_fit(fit, k[:, anchor], n[:, anchor], k2[:, anchor], n2[:, anchor],
                              tuple(NORMAL_CELL_NAMES[i] for i in anchor))
    fully_interior = fit['converged'] & ~fit['slope_boundary'] & ~fit['other_boundary']
    reference['bootstrap_all_parameters_interior_success_rate'] = float(fully_interior[1:].mean())
    interval_b = reference['slope']['interval']
    width_ratio = interval_b[1] / interval_b[0] if interval_b else None
    equiv = prompt_contrast(k2[:, [1, 2]], n2[:, [1, 2]], fit['slope'], fit['converged'])
    reasons = []
    if not fully_interior[0] or fully_interior[1:].mean() < 0.95:
        reasons.append('anchor fit or bootstrap parameter boundary')
    if width_ratio is None or width_ratio > 4:
        reasons.append('anchor slope interval ratio unavailable or exceeds 4')
    if equiv['point_extreme'] or equiv['bootstrap_extreme_rate'] > 0.05:
        reasons.append('uncorrected F or H at boundary too often')
    if equiv['estimate'] is None or equiv['bootstrap_parameter_valid_rate'] < 0.95:
        reasons.append('conditional parameter outside numerical bounds')
    return {'anchor': reference, 'anchor_slope_interval_ratio': width_ratio,
            'contrast': equiv, 'interpretable': not reasons, 'diagnostic_reasons': reasons}


def analyze_model(job):
    model, k_raw, n_raw, n_valid = job
    output = {'model': model, 'fits': {}}
    for name, (correction, excludes, drops) in VARIANTS.items():
        idx = [0, 2, 3, 4] if drops else [0, 1, 2, 3, 4]
        q = (n_valid if excludes else n_raw)[:, idx, :]
        p = k_raw[:, idx, :]
        kd, nd = p + correction, q + 2 * correction
        result = fit_batch(kd, nd)
        output['fits'][name] = summarize_fit(result, p, q, kd, nd, tuple(NORMAL_CELL_NAMES[i] for i in idx))
    output['conditional_TOST'] = {
        'raw': calibrated_analysis(k_raw, n_raw, correction=0),
        'add_0.5': calibrated_analysis(k_raw, n_raw, correction=0.5),
        'fixed_slope_add_0.5': {
            str(b): prompt_contrast(k_raw[:, [1, 2]] + 0.5, n_raw[:, [1, 2]] + 1,
                                    b, np.ones(len(k_raw), dtype=bool)) for b in FIXED_SLOPES
        },
    }
    print(f'{model}: complete', flush=True)
    return output


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_rules(project, output):
    rules = {}
    decisions = (project / 'DECISIONS.md').read_bytes()
    for name in RULES:
        source = output / f'{name}.md'
        sha = (output / f'{name}.sha256').read_text().split()[0]
        if digest(source) != sha or source.read_bytes() not in decisions:
            raise ValueError(f'Analysis rule seal or DECISIONS.md does not match: {source}')
        rules[name] = {'sha256': sha, 'timestamped_heading': source.read_text().splitlines()[0]}
    return rules


def analyze(project, output, workers):
    from m1_zroc_data import load_counts_panel

    rules = verify_rules(project, output)
    started = datetime.now(timezone.utc).isoformat()
    panel = load_counts_panel(project)
    if tuple(panel['prompts']) != NORMAL_CELL_NAMES or tuple(panel['states']) != ('FULL', 'OMIT-NEI'):
        raise ValueError('Working points/state order differs from frozen analysis rule')
    hit, valid = panel['hit'], panel['valid']
    if hit.shape != (400, 8, 5, 2) or len(set(panel['clusters'])) != 400 or np.any(hit > valid):
        raise ValueError('Panel has inconsistent matched item/claim counts')
    rng = np.random.default_rng(SEED)
    weights = np.vstack((np.ones(400), rng.multinomial(400, np.full(400, 1 / 400), SAMPLES)))

    def weighted(values):
        return (weights @ values.reshape(400, -1)).reshape(SAMPLES + 1, 8, 5, 2)

    raw_hit, valid_n = weighted(hit), weighted(valid)
    n_raw = weights.sum(axis=1)[:, None, None] * np.ones((1, 5, 2))
    jobs = [(model, raw_hit[:, i], n_raw, valid_n[:, i]) for i, model in enumerate(panel['models'])]
    if workers == 1:
        models = list(map(analyze_model, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            models = list(pool.map(analyze_model, jobs))
    gate = {}
    for name in VARIANTS:
        usable = [row for row in models if row['fits'][name]['slope_usable_for_gate']]
        above = [row['model'] for row in usable if row['fits'][name]['slope']['interval'][0] > 1]
        below = [row['model'] for row in usable if row['fits'][name]['slope']['interval'][1] < 1]
        gate[name] = {'above_one': above, 'below_one': below, 'usable_models': len(usable),
                      'n_above': len(above), 'branch': 'A' if len(above) >= 6 else 'B'}
    for name in ('raw', 'add_0.5'):
        unadjusted = {row['model']: row['conditional_TOST'][name]['contrast']['p_tost']
                      if row['conditional_TOST'][name]['interpretable'] else None for row in models}
        adjusted = holm(unadjusted)
        for row in models:
            value = row['conditional_TOST'][name]
            p = adjusted[row['model']]
            value['holm_p'] = p
            value['supports_equivalence'] = bool(value['interpretable'] and p is not None and p < 0.05
                                                and value['contrast']['inside_margin'])
    fixed = {}
    for slope in FIXED_SLOPES:
        name = str(slope)
        unadjusted = {row['model']: row['conditional_TOST']['fixed_slope_add_0.5'][name]['p_tost'] for row in models}
        adjusted = holm(unadjusted)
        passes = []
        for row in models:
            value = row['conditional_TOST']['fixed_slope_add_0.5'][name]
            value['holm_p'] = adjusted[row['model']]
            value['supports_equivalence'] = bool(value['holm_p'] is not None and value['holm_p'] < 0.05
                                                 and value['inside_margin'])
            if value['supports_equivalence']:
                passes.append(row['model'])
        fixed[name] = passes
    return {
        'status': 'post-confirmatory_offline_followup', 'analysis_started_at_utc': started,
        'finished_at_utc': datetime.now(timezone.utc).isoformat(), 'rules': rules,
        'seed': SEED, 'bootstrap_replicates': SAMPLES, 'claim_clusters': 400,
        'models': models, 'gate': gate, 'branch': gate['raw_five']['branch'],
        'fixed_slope_equivalence_holm_passes': fixed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path, help='JSON output for an independent replay; refuses overwrite')
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('--workers must be between 1 and 8')
    output = args.root / 'followup_2026_12_14'
    result = analyze(args.root, output, args.workers)
    path = args.output or (output / 'zroc_results.json')
    with path.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(path)


if __name__ == '__main__':
    main()
