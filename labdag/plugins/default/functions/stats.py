"""Descriptive statistics and hypothesis tests for numeric samples and counts."""

from math import isfinite
from typing import cast

import numpy as np
import scipy

import labdag as ld
from labdag.plugins.default._stats import HypothesisTest, Outcome, SampleStatistic, pair_samples, to_numbers, to_sample
from labdag.tables import Table
from labdag.types import MATRIX_DIMENSIONS

from .arrays import COLLECTION, SEQUENCE

# SciPy's Fisher exact test takes a 2 by 2 count table.
FISHER_TABLE_SHAPE = (2, 2)
# A sample variance needs two observations.
VARIANCE_OBSERVATIONS = 2
# Spearman's approximate p-value uses n - 2 degrees of freedom, so it needs three pairs.
SPEARMAN_PAIRS = 3
# SciPy's Shapiro-Wilk test needs three observations.
SHAPIRO_OBSERVATIONS = 3
# With one subject, the Friedman statistic equals the number of conditions minus one for any observations,
# so the test needs two subjects to depend on the data.
FRIEDMAN_SUBJECTS = 2


def make_alternative_input() -> ld.In[str]:
    """Returns the input that chooses the alternative hypothesis."""
    return ld.In(ld.Text, "two-sided", choices=("two-sided", "less", "greater"), is_required=True)


class Percentile(SampleStatistic):
    """Find the value at a percentile from 0 to 100 with linear interpolation."""

    KIND = "labdag.percentile"
    ABBREVIATION = "%ile"
    percentile = ld.In(ld.Number, 50, low=0, high=100, has_slider=True)

    def calculate(self, observations: np.ndarray) -> float:
        # update() calls calculate while every input holds a value.
        return np.percentile(observations.astype(float, copy=False), cast("float", self.percentile))


class PercentileRank(SampleStatistic):
    """Find the percentage rank of a score. Tied scores share their average rank."""

    KIND = "labdag.percentile_rank"
    score = ld.In(ld.Number)

    def calculate(self, observations: np.ndarray) -> float:
        # update() calls calculate while every input holds a value.
        score = cast("float", self.score)
        if not isfinite(score):
            raise ValueError("Score must be finite.")
        return scipy.stats.percentileofscore(observations, score, kind="rank")


class StandardDeviation(SampleStatistic):
    """Measure spread. Sample SD uses N - 1 and population SD uses N."""

    KIND = "labdag.standard_deviation"
    ABBREVIATION = "SD"
    mode = ld.In(ld.Text, "Sample", choices=("Sample", "Population"), is_required=True)

    def calculate(self, observations: np.ndarray) -> float:
        if self.mode == "Sample" and observations.size < VARIANCE_OBSERVATIONS:
            raise ValueError("Sample SD needs at least two observations.")
        return np.std(observations, ddof=int(self.mode == "Sample"), dtype=np.float64)


class Correlation(HypothesisTest):
    """Measure association in paired observations. Statistic gives the correlation coefficient.

    Spearman uses an approximate p-value and needs at least three pairs.
    """

    KIND = "labdag.correlation"
    x = ld.In(COLLECTION)
    y = ld.In(COLLECTION)
    method = ld.In(ld.Text, "Pearson", choices=("Pearson", "Spearman", "Kendall"), is_required=True)
    alternative = make_alternative_input()

    def calculate(self) -> Outcome:
        minimum = SPEARMAN_PAIRS if self.method == "Spearman" else VARIANCE_OBSERVATIONS
        x, y = pair_samples(to_sample(self.x, minimum), to_sample(self.y, minimum))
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
    alternative = make_alternative_input()

    def calculate(self) -> Outcome:
        # update() calls calculate while every input holds a value.
        mean = cast("float", self.mean)
        if not isfinite(mean):
            raise ValueError("The reference mean must be finite.")
        return scipy.stats.ttest_1samp(to_sample(self.array, VARIANCE_OBSERVATIONS), mean, alternative=self.alternative)


class IndependentTTest(HypothesisTest):
    """Compare two independent means. Welch allows unequal variances. Student pools them."""

    KIND = "labdag.independent_ttest"
    TITLE = "Independent t-test"
    first_sample = ld.In(COLLECTION)
    second_sample = ld.In(COLLECTION)
    method = ld.In(ld.Text, "Welch", choices=("Welch", "Student"), is_required=True)
    alternative = make_alternative_input()

    def calculate(self) -> Outcome:
        return scipy.stats.ttest_ind(
            to_sample(self.first_sample, VARIANCE_OBSERVATIONS),
            to_sample(self.second_sample, VARIANCE_OBSERVATIONS),
            equal_var=self.method == "Student",
            alternative=self.alternative,
        )


class PairedTTest(HypothesisTest):
    """Test whether the mean difference between paired observations equals zero."""

    KIND = "labdag.paired_ttest"
    TITLE = "Paired t-test"
    first_sample = ld.In(COLLECTION)
    second_sample = ld.In(COLLECTION)
    alternative = make_alternative_input()

    def calculate(self) -> Outcome:
        first_sample, second_sample = pair_samples(
            to_sample(self.first_sample, VARIANCE_OBSERVATIONS), to_sample(self.second_sample, VARIANCE_OBSERVATIONS)
        )
        return scipy.stats.ttest_rel(
            first_sample.astype(float, copy=False), second_sample, alternative=self.alternative
        )


class MannWhitneyU(HypothesisTest):
    """Compare independent samples by rank. Statistic gives U for the first sample."""

    KIND = "labdag.mann_whitney_u"
    TITLE = "Mann-Whitney U"
    first_sample = ld.In(COLLECTION)
    second_sample = ld.In(COLLECTION)
    alternative = make_alternative_input()

    def calculate(self) -> Outcome:
        return scipy.stats.mannwhitneyu(
            to_sample(self.first_sample), to_sample(self.second_sample), alternative=self.alternative
        )


class WilcoxonSignedRank(HypothesisTest):
    """Test whether the distribution of paired differences is symmetric about zero.

    Each difference subtracts the second sample's observation from the first sample's observation.
    """

    KIND = "labdag.wilcoxon_signed_rank"
    TITLE = "Wilcoxon Signed-Rank"
    first_sample = ld.In(COLLECTION)
    second_sample = ld.In(COLLECTION)
    alternative = make_alternative_input()

    def calculate(self) -> Outcome:
        first_sample, second_sample = pair_samples(to_sample(self.first_sample), to_sample(self.second_sample))
        return scipy.stats.wilcoxon(
            first_sample.astype(float, copy=False) - second_sample, alternative=self.alternative
        )


class KolmogorovSmirnov(HypothesisTest):
    """Compare the cumulative distributions of two independent continuous samples."""

    KIND = "labdag.kolmogorov_smirnov"
    TITLE = "Two-Sample Kolmogorov-Smirnov"
    first_sample = ld.In(COLLECTION)
    second_sample = ld.In(COLLECTION)
    alternative = make_alternative_input()

    def calculate(self) -> Outcome:
        return scipy.stats.ks_2samp(
            to_sample(self.first_sample), to_sample(self.second_sample), alternative=self.alternative
        )


class OneWayANOVA(HypothesisTest):
    """Compare independent group means. Add one row per group. Welch allows unequal variances."""

    KIND = "labdag.one_way_anova"
    TITLE = "One-Way Analysis of Variance (ANOVA)"
    groups = ld.Stack(minimum=2, sample=ld.In(COLLECTION))
    method = ld.In(ld.Text, "Classical", choices=("Classical", "Welch"), is_required=True)

    def calculate(self) -> Outcome:
        is_welch = self.method == "Welch"
        groups = [to_sample(entry.sample, VARIANCE_OBSERVATIONS if is_welch else 1) for entry in self.groups]
        return scipy.stats.f_oneway(*groups, equal_var=not is_welch)


class KruskalWallis(HypothesisTest):
    """Compare two or more independent groups by rank. Add one row per group."""

    KIND = "labdag.kruskal_wallis"
    TITLE = "Kruskal-Wallis"
    groups = ld.Stack(minimum=2, sample=ld.In(COLLECTION))

    def calculate(self) -> Outcome:
        return scipy.stats.kruskal(*(to_sample(entry.sample) for entry in self.groups))


class Friedman(HypothesisTest):
    """Compare three or more related conditions by rank. Keep subjects in the same order."""

    KIND = "labdag.friedman"
    groups = ld.Stack(minimum=3, sample=ld.In(COLLECTION))

    def calculate(self) -> Outcome:
        groups = pair_samples(*(to_sample(entry.sample, FRIEDMAN_SUBJECTS) for entry in self.groups))
        return scipy.stats.friedmanchisquare(*groups)


class ShapiroWilk(HypothesisTest):
    """Test a sample for normality. Above 5,000 observations the p-value can lose accuracy."""

    KIND = "labdag.shapiro_wilk"
    TITLE = "Shapiro-Wilk"
    array = ld.In(COLLECTION)

    def calculate(self) -> Outcome:
        observations = to_sample(self.array, SHAPIRO_OBSERVATIONS)
        if np.all(observations == observations[0]):
            raise ValueError("The normality test needs variation in the sample.")
        return scipy.stats.shapiro(observations)


class Levene(HypothesisTest):
    """Test for equal group variances. Median uses the Brown-Forsythe variant."""

    KIND = "labdag.levene"
    groups = ld.Stack(minimum=2, sample=ld.In(COLLECTION))
    center = ld.In(ld.Text, "Median", choices=("Median", "Mean"), is_required=True)

    def calculate(self) -> Outcome:
        groups = [to_sample(entry.sample, VARIANCE_OBSERVATIONS) for entry in self.groups]
        return scipy.stats.levene(*groups, center=self.center.lower())


def to_counts(value: object) -> np.ndarray:
    counts = to_numbers(value)
    if np.any(counts < 0) or (counts.dtype.kind == "f" and np.any(counts != np.floor(counts))):
        raise ValueError("Observed counts must be nonnegative whole numbers.")
    return counts


def to_contingency(value: object) -> np.ndarray:
    if isinstance(value, Table):
        value = np.asarray(list(value.columns.values())).T
    counts = to_counts(value)
    if counts.ndim != MATRIX_DIMENSIONS or min(counts.shape) <= 1:
        raise ValueError("Use a count table with at least two rows and two columns.")
    if not counts.any(axis=0).all() or not counts.any(axis=1).all():
        raise ValueError("Each row and column needs a positive total.")
    return counts


class ChiSquareIndependence(HypothesisTest):
    """Test for an association between two categorical variables in a table of observed counts."""

    KIND = "labdag.chi_square_independence"
    TITLE = "Chi-Square Independence"
    observed = ld.In(SEQUENCE)
    yates_correction = ld.In(ld.Bool, default=False)

    def calculate(self) -> Outcome:
        return scipy.stats.chi2_contingency(to_contingency(self.observed), correction=self.yates_correction)


class ChiSquareGoodnessOfFit(HypothesisTest):
    """Compare counts across categories. Leave expected unwired for equal frequencies."""

    KIND = "labdag.chi_square_goodness_of_fit"
    TITLE = "Chi-Square Goodness of Fit"
    observed = ld.In(COLLECTION)
    expected = ld.In(COLLECTION)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.optional_inputs = ("expected",)

    def rewired(self):
        optional = () if self.is_wired("expected") else ("expected",)
        if self.optional_inputs != optional:
            self.optional_inputs = optional
            self.touch()

    def calculate(self) -> Outcome:
        observed = to_counts(self.observed)
        if observed.ndim != 1 or observed.size <= 1 or not observed.any():
            raise ValueError("Use counts for at least two categories with a positive total.")
        expected = None
        if self.expected is not None:
            expected = to_sample(self.expected)
            if expected.shape != observed.shape or np.any(expected <= 0):
                raise ValueError("Supply one positive expected count per category.")
        return scipy.stats.chisquare(observed, f_exp=expected)


class FisherExact(HypothesisTest):
    """Test for association in a 2 by 2 count table. Statistic gives the sample odds ratio."""

    KIND = "labdag.fisher_exact"
    TITLE = "Fisher's Exact Test"
    observed = ld.In(SEQUENCE)
    alternative = make_alternative_input()

    def calculate(self) -> Outcome:
        table = to_contingency(self.observed)
        if table.shape != FISHER_TABLE_SHAPE:
            raise ValueError("Fisher's exact test needs a 2 by 2 count table.")
        return scipy.stats.fisher_exact(table, alternative=self.alternative)


class BinomialTest(HypothesisTest):
    """Compare the observed success rate with a specified probability using an exact test."""

    KIND = "labdag.binomial_test"
    successes = ld.In(ld.Number, None)
    trials = ld.In(ld.Number, None)
    probability = ld.In(ld.Number, 0.5, low=0, high=1, has_slider=True)
    alternative = make_alternative_input()

    def calculate(self) -> Outcome:
        # update() calls calculate while every input holds a value.
        successes, trials = cast("float", self.successes), cast("float", self.trials)
        if not all(float(count).is_integer() for count in (successes, trials)):
            raise ValueError("Successes and trials must be whole numbers.")
        return scipy.stats.binomtest(int(successes), int(trials), self.probability, alternative=self.alternative)
