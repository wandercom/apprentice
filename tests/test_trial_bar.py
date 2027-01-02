"""Checks for the repeated-trial binomial test on synthetic results."""

import math
import random
import unittest

from trial_bar import clears


class TestTrialBar(unittest.TestCase):
    def test_first_two_tries_clear_but_third_does_not(self):
        for right, total, expected in ((22, 22, 0.8**22), (90, 100, 0.005696380955793505)):
            for prior, passes in enumerate((True, True, False)):
                with self.subTest(right=right, prior=prior):
                    passed, chance, allowed = clears(right, total, 0.8, prior)
                    self.assertIs(passed, passes)
                    self.assertAlmostEqual(chance, expected, delta=1e-16)
                    self.assertEqual(allowed, 0.05 / ((prior + 1) * (prior + 2)))

    def test_88_of_100_misses_the_first_bar(self):
        result = clears(88, 100, 0.8, 0)
        self.assertAlmostEqual(result.chance, 0.02532875322139697, delta=1e-15)
        self.assertFalse(result.passed)

    def test_ten_perfect_answers_never_clear(self):
        for prior in (0, 1, 2, 49, 9_999):
            result = clears(10, 10, 0.8, prior)
            self.assertEqual(result.chance, 0.8**10)
            self.assertFalse(result.passed)

    def test_allowances_stay_within_risk(self):
        tries = 10_000
        spent = math.fsum(clears(10, 10, 0.8, prior).allowed for prior in range(tries))
        self.assertLess(spent, 0.05)
        self.assertAlmostEqual(spent, 0.05 * tries / (tries + 1), delta=1e-16)

    def test_histories_at_the_mark(self):
        rng = random.Random(2026)
        histories, candidates, total, mark = 2_000, 20, 100, 0.8
        histories_with_a_pass = 0
        for _ in range(histories):
            ever_passed = False
            for prior in range(candidates):
                right = sum(rng.random() < mark for _ in range(total))
                if clears(right, total, mark, prior).passed:
                    ever_passed = True
            histories_with_a_pass += ever_passed
        self.assertLessEqual(histories_with_a_pass, 0.06 * histories)

    def test_inclusive_tail_and_custom_risk_at_the_boundary(self):
        # At p=1/4, two hits have probability 9/64 and three have 1/64.
        risk = 20 / 64
        self.assertEqual(clears(2, 3, 0.25, 0, risk=risk), (True, 10 / 64, 10 / 64))
        self.assertFalse(clears(2, 3, 0.25, 0, risk=math.nextafter(risk, 0)).passed)

    def test_every_score_matches_the_direct_binomial_sum(self):
        # With these denominators and sample size every term fits exactly in a float.
        total = 12
        for mark in (0.125, 0.5, 0.875):
            for right in range(total + 1):
                with self.subTest(mark=mark, right=right):
                    expected = sum(
                        math.comb(total, hits) * mark**hits * (1 - mark) ** (total - hits)
                        for hits in range(right, total + 1)
                    )
                    self.assertEqual(clears(right, total, mark, 0).chance, expected)

    def test_large_symmetric_sample(self):
        # Exactly half of all outcomes have a majority of hits.
        self.assertEqual(clears(1_024, 2_047, 0.5, 0).chance, 0.5)

    def test_positive_chance_cannot_clear_zero_risk_even_if_it_underflows(self):
        self.assertFalse(clears(2_047, 2_047, 0.5, 0, risk=0.0).passed)

    def test_endpoints_and_empty_sample(self):
        self.assertEqual(clears(0, 0, 0.8, 0).chance, 1.0)
        self.assertEqual(clears(0, 10, 0.0, 0).chance, 1.0)
        self.assertEqual(clears(1, 10, 0.0, 0), (True, 0.0, 0.025))
        self.assertEqual(clears(10, 10, 1.0, 0), (False, 1.0, 0.025))

    def test_invalid_counts(self):
        for right, total, prior in (
            (-1, 10, 0), (0, -1, 0), (1, 10, -1), (11, 10, 0), (1, 10, 0.5), (True, 10, 0)
        ):
            with self.subTest(right=right, total=total, prior=prior), self.assertRaises(ValueError):
                clears(right, total, 0.8, prior)

    def test_invalid_probabilities(self):
        for invalid in (-0.01, 1.01, math.nan):
            with self.subTest(value=invalid):
                self.assertRaises(ValueError, clears, 1, 10, invalid, 0)
                self.assertRaises(ValueError, clears, 1, 10, 0.8, 0, risk=invalid)
