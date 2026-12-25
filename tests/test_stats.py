import pytest

from refund_lab.stats import (
    bootstrap,
    coverage,
    exact_upper,
    mcnemar,
    one_per_setup,
    setups_needed,
    verdict,
)


def test_zero_errors_in_150_is_not_proof_of_zero():
    assert exact_upper(0, 150) == pytest.approx(0.0198, abs=0.0001)
    assert exact_upper(0, 15) == pytest.approx(0.181, abs=0.001)  # the most the pilot can show


def test_one_error_needs_236_genuine_claims():
    assert exact_upper(1, 235) > 0.02 >= exact_upper(1, 236)


def test_exact_bound_matches_published_values():
    # Clopper-Pearson one-sided 95%, checked against scipy's beta distribution.
    assert exact_upper(3, 40) == pytest.approx(0.182587, abs=1e-6)
    assert exact_upper(5, 5) == 1.0


def test_mcnemar_by_hand():
    # 1 against 9: 2 x (1 + 10) / 1024
    assert mcnemar(1, 9) == mcnemar(9, 1) == pytest.approx(22 / 1024)
    assert mcnemar(0, 0) == 1.0


def test_related_photos_give_a_wider_range_than_independent_ones():
    values = [1.0] * 30 + [0.0] * 30
    alone = bootstrap(values, [str(i) for i in range(60)], 4000, seed=1)
    grouped = bootstrap(values, [str(i // 10) for i in range(60)], 4000, seed=1)
    assert alone.value == grouped.value == 0.5
    assert grouped.high - grouped.low > 2 * (alone.high - alone.low)
    assert grouped.setups == 6


def test_bootstrap_is_repeatable_and_handles_no_cases():
    data = ([1, 0, 0, 1], list("aabb"), 1000)
    assert bootstrap(*data, seed=3) == bootstrap(*data, seed=3)
    assert bootstrap([], [], 1000, seed=3) is None


def test_one_case_per_setup_ignores_file_order():
    setups = {f"c{i}": f"s{i % 3}" for i in range(12)}
    picked = one_per_setup(list(setups), setups, seed=5)
    assert len(picked) == 3 and {setups[i] for i in picked} == {"s0", "s1", "s2"}
    assert picked == one_per_setup(list(reversed(setups)), setups, seed=5)


@pytest.mark.parametrize(("measured", "bounds", "result"), [
    (0.015, [0.03], "Fail"), (0.0, [0.009], "Pass"), (0.0, [0.0, 0.18], "Inconclusive"),
    (0.01, [0.01], "Pass"), (-0.05, [0.02], "Inconclusive"),
])
def test_verdicts_at_a_1_point_limit(measured, bounds, result):
    assert verdict(measured, bounds, 0.01) == result


def test_setups_needed_for_each_limit():
    assert [setups_needed(0.02, k) for k in range(3)] == [149, 236, 313]
    assert setups_needed(0.01) == 299
    assert setups_needed(0.05) == 59


def test_coverage_is_a_share_and_repeatable():
    first = coverage([2] * 40, runs=60, seed=1)
    assert 0.8 < first <= 1 and first == coverage([2] * 40, runs=60, seed=1)
