"""Unified decision rules and categories for the Gatekeeper pipeline."""

from enum import Enum
import numpy as np


class Decision(str, Enum):
    ORAL = "oral"
    RETAKE = "retake"
    NOT_ORAL = "not_oral"


class DecisionDetail(str, Enum):
    ACCEPT = "accept"
    RETAKE_QUALITY = "retake_quality"
    RETAKE_UNCERTAIN = "retake_uncertain"
    REJECT = "reject"


def decide(score, quality_ok, accept_threshold, reject_threshold):
    """Vectorized or scalar decision function.

    Rule:
      quality check fails       -> "retake"
      score > accept_threshold  -> "oral"
      score > reject_threshold  -> "retake"
      otherwise                 -> "not_oral"
    """
    is_scalar = np.isscalar(score)
    s = np.asarray(score)
    ok = np.asarray(quality_ok)

    res = np.where(~ok, Decision.RETAKE.value,
                   np.where(s > accept_threshold, Decision.ORAL.value,
                            np.where(s > reject_threshold, Decision.RETAKE.value,
                                     Decision.NOT_ORAL.value)))
    return str(res.item()) if is_scalar else res


def decide_detailed(score, quality_ok, accept_threshold, reject_threshold):
    """Returns detailed outcome category for evaluation and reporting:
      accept, retake_quality, retake_uncertain, reject.
    """
    is_scalar = np.isscalar(score)
    s = np.asarray(score)
    ok = np.asarray(quality_ok)

    res = np.where(~ok, DecisionDetail.RETAKE_QUALITY.value,
                   np.where(s > accept_threshold, DecisionDetail.ACCEPT.value,
                            np.where(s > reject_threshold, DecisionDetail.RETAKE_UNCERTAIN.value,
                                     DecisionDetail.REJECT.value)))
    return str(res.item()) if is_scalar else res


def compute_thresholds(cv_scores, accept_far=0.01, reject_far=0.02):
    """Calculates accept and reject thresholds from CV non-oral negative scores.
    accept_far (e.g. 0.01) -> 99th percentile
    reject_far (e.g. 0.02) -> 98th percentile
    """
    accept_t = float(np.quantile(cv_scores, 1.0 - accept_far))
    reject_t = float(np.quantile(cv_scores, 1.0 - reject_far))
    return accept_t, reject_t

