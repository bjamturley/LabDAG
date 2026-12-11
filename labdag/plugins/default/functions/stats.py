"""Descriptive statistics and hypothesis tests for numeric samples and counts."""

from math import isfinite
from typing import cast

import numpy as np
import scipy

import labdag as ld
from labdag.plugins.default._stats import HypothesisTest, Outcome, SampleStatistic, matched, numbers, sample
from labdag.tables import Table

from .arrays import COLLECTION, SEQUENCE

CONTINGENCY_DIMENSIONS = 2


def alternative() -> ld.In[str]:
    return ld.In(ld.Text, "two-sided", choices=("two-sided", "less", "greater"), is_required=True)


class Percentile(SampleStatistic):
    """Find the value at a percentile from 0 to 100 with linear interpolation."""

    KIND = "labdag.percentile"
    ABBREVIATION = "%ile"
    percentile = ld.In(ld.Number, 50, low=0, high=100, has_slider=True)

    def calculate(self, data: np.ndarray) -> float:
        # update() calls calculate while every input holds a value.
        return np.percentile(data.astype(float, copy=False), cast("float", self.percentile))


class PercentileRank(SampleStatistic):
    """Find the percentage rank of a score. Tied scores share their average rank."""

    KIND = "labdag.percentile_rank"
    score = ld.In(ld.Number)

    def calculate(self, data: np.ndarray) -> float:
        # update() calls calculate while every input holds a value.
        score = cast("float", self.score)
        if not isfinite(score):
            raise ValueError("Score must be finite.")
        return scipy.stats.percentileofscore(data, score, kind="rank")


class StandardDeviation(SampleStatistic):
    """Measure spread. Sample SD uses N - 1 and population SD uses N."""

    KIND = "labdag.standard_deviation"
    ABBREVIATION = "SD"
    mode = ld.In(ld.Text, "Sample", choices=("Sample", "Population"), is_required=True)

    def calculate(self, data: np.ndarray) -> float:
        if self.mode == "Sample" and data.size <= 1:
            raise ValueError("Sample SD needs at least two observations.")
        return np.std(data, ddof=int(self.mode == "Sample"), dtype=np.float64)


class Correlation(HypothesisTest):
    """Measure association in paired observations. Statistic gives the correlation coefficient.

    Spearman uses an approximate p-value and needs at least three pairs.
    """

    KIND = "labdag.correlation"
    x = ld.In(COLLECTION)
    y = ld.In(COLLECTION)
    method = ld.In(ld.Text, "Pearson", choices=("Pearson", "Spearman", "Kendall"), is_required=True)
    alternative = alternative()

    def calculate(self) -> Outcome:
        minimum = 3 if self.method == "Spearman" else 2
        x, y = matched(sample(self.x, minimum), sample(self.y, minimum))
        if np.all(x == x[0]) or np.all(y == y[0]):
            raise ValueError("Correlation needs variation in both samples.")
        methods = {
            "Pearson": scipy.stats.pearsonr,
            "Spearman": scipy.stats.spearmanr,
            "Kendall": scipy.stats.kendalltau,
        }
        return methods[self.method](x, y, alternative=self.alternative)


class OneSampleTTest(HypothesisTest):
    """Compare a sample mean with the specified population mean."""

    KIND = "labdag.one_sample_ttest"
    TITLE = "One-Sample t-test"
    array = ld.In(COLLECTION)
    mean = ld.In(ld.Number)
    alternative = alternative()

    def calculate(self) -> Outcome:
        # update() calls calculate while every input holds a value.
        mean = cast("float", self.mean)
        if not isfinite(mean):
            raise ValueError("The reference mean must be finite.")
        return scipy.stats.ttest_1samp(sample(self.array, 2), mean, alternative=self.alternative)


class IndependentTTest(HypothesisTest):
    """Compare two independent means. Welch allows unequal variances. Student pools them."""

    KIND = "labdag.independent_ttest"
    TITLE = "Independent t-test"
    first_sample = ld.In(COLLECTION)
    second_sample = ld.In(COLLECTION)
    method = ld.In(ld.Text, "Welch", choices=("Welch", "Student"), is_required=True)
    alternative = alternative()

    def calculate(self) -> Outcome:
        return scipy.stats.ttest_ind(
            sample(self.first_sample, 2),
            sample(self.second_sample, 2),
            equal_var=self.method == "Student",
            alternative=self.alternative,
        )


class PairedTTest(HypothesisTest):
    """Test whether the mean difference between paired observations equals zero."""

    KIND = "labdag.paired_ttest"
    TITLE = "Paired t-test"
    first_sample = ld.In(COLLECTION)
    second_sample = ld.In(COLLECTION)
    alternative = alternative()

    def calculate(self) -> Outcome:
        first_sample, second_sample = matched(sample(self.first_sample, 2), sample(self.second_sample, 2))
        return scipy.stats.ttest_rel(
            first_sample.astype(float, copy=False), second_sample, alternative=self.alternative
        )


class MannWhitneyU(HypothesisTest):
    """Compare independent samples by rank. Statistic gives U for the first sample."""

    KIND = "labdag.mann_whitney_u"
    TITLE = "Mann-Whitney U"
    first_sample = ld.In(COLLECTION)
    second_sample = ld.In(COLLECTION)
    alternative = alternative()

    def calculate(self) -> Outcome:
        return scipy.stats.mannwhitneyu(
            sample(self.first_sample), sample(self.second_sample), alternative=self.alternative
        )


class WilcoxonSignedRank(HypothesisTest):
    """Test whether paired differences follow a distribution symmetric about zero.

    Each difference subtracts the second sample's observation from the first sample's observation.
    """

    KIND = "labdag.wilcoxon_signed_rank"
    TITLE = "Wilcoxon Signed-Rank"
    first_sample = ld.In(COLLECTION)
    second_sample = ld.In(COLLECTION)
    alternative = alternative()

    def calculate(self) -> Outcome:
        first_sample, second_sample = matched(sample(self.first_sample), sample(self.second_sample))
        return scipy.stats.wilcoxon(
            first_sample.astype(float, copy=False) - second_sample, alternative=self.alternative
        )


class KolmogorovSmirnov(HypothesisTest):
    """Compare the cumulative distributions of two independent continuous samples."""

    KIND = "labdag.kolmogorov_smirnov"
    TITLE = "Two-Sample Kolmogorov-Smirnov"
    first_sample = ld.In(COLLECTION)
    second_sample = ld.In(COLLECTION)
    alternative = alternative()

    def calculate(self) -> Outcome:
        return scipy.stats.ks_2samp(sample(self.first_sample), sample(self.second_sample), alternative=self.alternative)


class OneWayANOVA(HypothesisTest):
    """Compare independent group means. Add one row per group. Welch allows unequal variances."""

    KIND = "labdag.one_way_anova"
    TITLE = "One-Way Analysis of Variance (ANOVA)"
    groups = ld.Stack(minimum=2, sample=ld.In(COLLECTION))
    method = ld.In(ld.Text, "Classical", choices=("Classical", "Welch"), is_required=True)

    def calculate(self) -> Outcome:
        welch = self.method == "Welch"
        groups = [sample(row.sample, 2 if welch else 1) for row in self.groups]
        return scipy.stats.f_oneway(*groups, equal_var=not welch)


class KruskalWallis(HypothesisTest):
    """Compare two or more independent groups by rank. Add one row per group."""

    KIND = "labdag.kruskal_wallis"
    TITLE = "Kruskal-Wallis"
    groups = ld.Stack(minimum=2, sample=ld.In(COLLECTION))

    def calculate(self) -> Outcome:
        return scipy.stats.kruskal(*(sample(row.sample) for row in self.groups))


class Friedman(HypothesisTest):
    """Compare three or more related conditions by rank. Keep subjects in the same order."""

    KIND = "labdag.friedman"
    groups = ld.Stack(minimum=3, sample=ld.In(COLLECTION))

    def calculate(self) -> Outcome:
        groups = matched(*(sample(row.sample, 2) for row in self.groups))
        return scipy.stats.friedmanchisquare(*groups)


class ShapiroWilk(HypothesisTest):
    """Test a sample for normality. Above 5,000 observations the p-value can lose accuracy."""

    KIND = "labdag.shapiro_wilk"
    TITLE = "Shapiro-Wilk"
    array = ld.In(COLLECTION)

    def calculate(self) -> Outcome:
        data = sample(self.array, 3)
        if np.all(data == data[0]):
            raise ValueError("The normality test needs variation in the sample.")
        return scipy.stats.shapiro(data)


class Levene(HypothesisTest):
    """Test for equal group variances. Median uses the Brown-Forsythe variant."""

    KIND = "labdag.levene"
    groups = ld.Stack(minimum=2, sample=ld.In(COLLECTION))
    center = ld.In(ld.Text, "Median", choices=("Median", "Mean"), is_required=True)

    def calculate(self) -> Outcome:
        groups = [sample(row.sample, 2) for row in self.groups]
        return scipy.stats.levene(*groups, center=self.center.lower())


def counts(value: object) -> np.ndarray:
    data = numbers(value)
    if np.any(data < 0) or (data.dtype.kind == "f" and np.any(data != np.floor(data))):
        raise ValueError("Observed counts must be nonnegative whole numbers.")
    return data


def contingency(value: object) -> np.ndarray:
    if isinstance(value, Table):
        value = np.asarray(list(value.columns.values())).T
    data = counts(value)
    if data.ndim != CONTINGENCY_DIMENSIONS or min(data.shape) <= 1:
        raise ValueError("Use a count table with at least two rows and two columns.")
    if not data.any(axis=0).all() or not data.any(axis=1).all():
        raise ValueError("Each row and column needs a positive total.")
    return data


class ChiSquareIndependence(HypothesisTest):
    """Test for an association between two categorical variables in a table of observed counts."""

    KIND = "labdag.chi_square_independence"
    TITLE = "Chi-Square Independence"
    observed = ld.In(SEQUENCE)
    yates_correction = ld.In(ld.Bool, default=False)

    def calculate(self) -> Outcome:
        return scipy.stats.chi2_contingency(contingency(self.observed), correction=self.yates_correction)


class ChiSquareGoodnessOfFit(HypothesisTest):
    """Compare counts across categories. Leave expected unwired for equal frequencies."""

    KIND = "labdag.chi_square_goodness_of_fit"
    TITLE = "Chi-Square Goodness of Fit"
    observed = ld.In(COLLECTION)
    expected = ld.In(COLLECTION)

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.optional_inputs = ("expected",)

    def relinked(self):
        optional = () if self.is_wired("expected") else ("expected",)
        if self.optional_inputs != optional:
            self.optional_inputs = optional
            self.touch()

    def calculate(self) -> Outcome:
        observed = counts(self.observed)
        if observed.ndim != 1 or observed.size <= 1 or not observed.any():
            raise ValueError("Use counts for at least two categories with a positive total.")
        expected = None
        if self.expected is not None:
            expected = sample(self.expected)
            if expected.shape != observed.shape or np.any(expected <= 0):
                raise ValueError("Supply one positive expected count per category.")
        return scipy.stats.chisquare(observed, f_exp=expected)


class FisherExact(HypothesisTest):
    """Test for association in a 2 by 2 count table. Statistic gives the sample odds ratio."""

    KIND = "labdag.fisher_exact"
    TITLE = "Fisher's Exact Test"
    observed = ld.In(SEQUENCE)
    alternative = alternative()

    def calculate(self) -> Outcome:
        table = contingency(self.observed)
        if table.shape != (2, 2):
            raise ValueError("Fisher's exact test needs a 2 by 2 count table.")
        return scipy.stats.fisher_exact(table, alternative=self.alternative)


class BinomialTest(HypothesisTest):
    """Compare the observed success rate with a specified probability using an exact test."""

    KIND = "labdag.binomial_test"
    successes = ld.In(ld.Number, None)
    trials = ld.In(ld.Number, None)
    probability = ld.In(ld.Number, 0.5, low=0, high=1, has_slider=True)
    alternative = alternative()

    def calculate(self) -> Outcome:
        # update() calls calculate while every input holds a value.
        successes, trials = cast("float", self.successes), cast("float", self.trials)
        if not all(float(n).is_integer() for n in (successes, trials)):
            raise ValueError("Successes and trials must be whole numbers.")
        return scipy.stats.binomtest(int(successes), int(trials), self.probability, alternative=self.alternative)
