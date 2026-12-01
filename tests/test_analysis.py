"""analysis 테스트"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy import stats

from fe.analysis import corrected_ttest


def test_no_difference_gives_p_one():
    assert corrected_ttest(np.zeros(25)) == (0.0, 1.0)


def test_constant_difference_gives_p_zero():
    t, p = corrected_ttest(np.full(25, 0.01))
    assert t == np.inf and p == 0.0


def test_sign_flips_t_but_not_p():
    diff = np.random.default_rng(0).normal(0.01, 0.02, 25)
    t_pos, p_pos = corrected_ttest(diff)
    t_neg, p_neg = corrected_ttest(-diff)
    assert np.isclose(t_pos, -t_neg) and np.isclose(p_pos, p_neg)


def test_correction_is_more_conservative_than_plain_paired_test():
    """보정 t-검정은 일반 t-검정보다 p값이 커야 함"""
    diff = np.random.default_rng(1).normal(0.01, 0.02, 25)
    _, p_corrected = corrected_ttest(diff)
    p_plain = stats.ttest_1samp(diff, 0).pvalue
    assert p_corrected > p_plain


def test_matches_formula():
    """t = 평균 / sqrt(분산 * (1/n + 1/4))"""
    diff = np.random.default_rng(2).normal(0.005, 0.03, 25)
    t, p = corrected_ttest(diff)
    expected_t = diff.mean() / np.sqrt(diff.var(ddof=1) * (1 / 25 + 1 / 4))
    assert np.isclose(t, expected_t)
    assert np.isclose(p, 2 * stats.t.sf(abs(expected_t), df=24))


if __name__ == "__main__":
    for name, func in list(globals().items()):
        if name.startswith("test_"):
            func()
            print("통과:", name)
