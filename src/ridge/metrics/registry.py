from __future__ import annotations

from typing import Callable, Dict
import math

from ridge.schemas.runlog import RunLog

def _topk_keys(scores, k: int):
    return sorted(scores, key=scores.get, reverse=True)[:k]

def _speed_e2e(run_log: RunLog) -> float:
    return run_log.t_oracle_full / run_log.latency_total

def _r_at_k(run_log: RunLog) -> float:
    gt = run_log.gt_agg
    est = run_log.est_agg
    k = run_log.config['k']  

    topk_true = set(_topk_keys(gt, k))
    topk_est = set(_topk_keys(est, k))

    return len(topk_true & topk_est) / float(k)

def _ndcg_at_k(run_log: RunLog) -> float:
    gt = run_log.gt_agg
    est = run_log.est_agg
    k = run_log.config['k']

    order_est = _topk_keys(est, k)
    rels = [gt.get(w, 0.0) for w in order_est]

    def dcg(vals):
        return sum(v / math.log2(i + 2) for i, v in enumerate(vals))

    best = sorted(gt.values(), reverse=True)[:k]
    return dcg(rels) / max(1e-12, dcg(best))


def _score_error(run_log: RunLog) -> float:
    gt = run_log.gt_agg
    est = run_log.est_agg
    k = run_log.config['k']

    topk_est = _topk_keys(est, k)

    errs = []
    for w in topk_est:
        if w in gt:
            errs.append(abs(est[w] - gt[w]))

    if not errs:
        return 0.0
    return sum(errs) / len(errs)



METRIC_REGISTRY: Dict[str, Callable[[RunLog], float]] = {
    "speed_e2e": _speed_e2e,
    "r_at_k": _r_at_k,
    "ndcg_at_k": _ndcg_at_k,
    "score_error": _score_error,
}

