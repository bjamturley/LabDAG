from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from scipy import stats

import labdag as ld
from labdag.graph import Graph, NodeT
from labdag.node import Node, raise_failure
from labdag.plugins.default._stats import Outcome
from labdag.plugins.default.functions import stats as nodes
from labdag.plugins.default.objects import Array, List
from labdag.tables import Table
from labdag.ui.window import Window


def run(kind: type[NodeT], *, failed: Callable[[str], None] = raise_failure, **inputs: object) -> NodeT:
    graph = Graph(failed=failed)
    node = graph.add(kind)
    for name, value in inputs.items():
        graph.send(node, name, value)
    graph.play()
    graph.flush()
    return node


def assert_test(node: Node, outcome: Outcome):
    assert not node.graph.copy_failures()
    assert node.sent == pytest.approx({"statistic": outcome.statistic, "p_value": outcome.pvalue})


@pytest.mark.usefixtures("app")
def test_stats_search_adds_nodes_from_the_functions_menu():
    cases = [
        ("%ile", "Percentile", nodes.Percentile),
        ("SD", "Standard Deviation", nodes.StandardDeviation),
        ("corr", "Correlation", nodes.Correlation),
        ("ANOVA", "One-Way Analysis of Variance (ANOVA)", nodes.OneWayANOVA),
    ]
    window = Window({"functions.stats": [kind for _, _, kind in cases]})
    for query, title, kind in cases:
        window.search.match(query)
        assert window.search.results.count() == 1
        match = window.search.results.item(0)
        assert match is not None
        assert match.text() == title
        assert match.data(Qt.ItemDataRole.AccessibleDescriptionRole) == "Functions / Stats"
        window.search.choose(match)
        assert type(window.scene.graph.nodes[-1]) is kind
        assert window.scene.read_title(window.scene.graph.nodes[-1]) == title
    window.close()


def test_percentiles_and_sd_recompute_on_the_same_wire():
    graph = Graph()
    source, percentile, rank, sd = (
        graph.add(List),
        graph.add(nodes.Percentile),
        graph.add(nodes.PercentileRank),
        graph.add(nodes.StandardDeviation),
    )
    for node in (percentile, rank, sd):
        graph.connect(source, "out", node, "array")
    graph.send(source, "value", [[1, 2], [2, 7]])
    rank.score = 2
    graph.play()
    graph.flush()
    assert not graph.copy_failures()
    assert percentile.sent["out"] == 2
    assert rank.sent["out"] == 62.5
    assert sd.sent["out"] == pytest.approx(np.sqrt(22 / 3))

    sd.mode = "Population"
    for level, expected in [(0, 1), (75, 3.25), (100, 7)]:
        percentile.percentile = level
        graph.flush()
        assert percentile.sent["out"] == expected
    assert sd.sent["out"] == pytest.approx(np.sqrt(22 / 4))
    graph.disconnect(source, "out", sd, "array")
    graph.flush()
    assert sd.sent["out"] is None
    sd.array = [3]
    graph.flush()
    assert sd.sent["out"] == 0


FIRST_SAMPLE = [2, 5, 3, 7, 9, 4]
SECOND_SAMPLE = np.array([5, 2, 6, 3, 8, 9])
THIRD_SAMPLE = [4, 8, 4, 5, 7, 12]


@pytest.mark.parametrize(
    ("method", "reference"),
    [
        ("Pearson", stats.pearsonr),
        ("Spearman", stats.spearmanr),
        ("Kendall", stats.kendalltau),
    ],
)
def test_correlation_sends_the_coefficient_and_a_directional_p_value(method: str, reference: Callable):
    node = run(nodes.Correlation, x=FIRST_SAMPLE, y=SECOND_SAMPLE, method=method, alternative="greater")
    assert_test(node, reference(FIRST_SAMPLE, SECOND_SAMPLE, alternative="greater"))


@pytest.mark.parametrize(
    ("kind", "inputs", "outcome"),
    [
        (
            nodes.OneSampleTTest,
            {"array": FIRST_SAMPLE, "mean": 4},
            stats.ttest_1samp(FIRST_SAMPLE, 4),
        ),
        (
            nodes.IndependentTTest,
            {"first_sample": FIRST_SAMPLE, "second_sample": SECOND_SAMPLE[:3]},
            stats.ttest_ind(FIRST_SAMPLE, SECOND_SAMPLE[:3], equal_var=False),
        ),
        (
            nodes.IndependentTTest,
            {"first_sample": FIRST_SAMPLE, "second_sample": SECOND_SAMPLE[:3], "method": "Student"},
            stats.ttest_ind(FIRST_SAMPLE, SECOND_SAMPLE[:3], equal_var=True),
        ),
        (
            nodes.PairedTTest,
            {"first_sample": np.array(FIRST_SAMPLE, np.uint8), "second_sample": np.array(SECOND_SAMPLE, np.uint8)},
            stats.ttest_rel(FIRST_SAMPLE, SECOND_SAMPLE),
        ),
        (
            nodes.MannWhitneyU,
            {"first_sample": FIRST_SAMPLE, "second_sample": SECOND_SAMPLE[:4]},
            stats.mannwhitneyu(FIRST_SAMPLE, SECOND_SAMPLE[:4]),
        ),
        (
            nodes.WilcoxonSignedRank,
            {
                "first_sample": np.array(FIRST_SAMPLE, np.uint8),
                "second_sample": np.array(SECOND_SAMPLE, np.uint8),
                "alternative": "less",
            },
            stats.wilcoxon(FIRST_SAMPLE, SECOND_SAMPLE, alternative="less"),
        ),
        (
            nodes.KolmogorovSmirnov,
            {"first_sample": FIRST_SAMPLE, "second_sample": SECOND_SAMPLE},
            stats.ks_2samp(FIRST_SAMPLE, SECOND_SAMPLE),
        ),
        (nodes.ShapiroWilk, {"array": FIRST_SAMPLE}, stats.shapiro(FIRST_SAMPLE)),
        (nodes.ChiSquareGoodnessOfFit, {"observed": FIRST_SAMPLE}, stats.chisquare(FIRST_SAMPLE)),
        (
            nodes.ChiSquareGoodnessOfFit,
            {"observed": [6, 4], "expected": [2.5, 7.5]},
            stats.chisquare([6, 4], [2.5, 7.5]),
        ),
        (
            nodes.ChiSquareIndependence,
            {"observed": [[10, 5, 4], [5, 9, 8]]},
            stats.chi2_contingency([[10, 5, 4], [5, 9, 8]], correction=False),
        ),
        (
            nodes.ChiSquareIndependence,
            {"observed": [[3, 7], [6, 2]], "yates_correction": True},
            stats.chi2_contingency([[3, 7], [6, 2]], correction=True),
        ),
        (
            nodes.FisherExact,
            {"observed": Table({"a": [4, 5], "b": [9, 1]}), "alternative": "less"},
            stats.fisher_exact([[4, 9], [5, 1]], alternative="less"),
        ),
        (
            nodes.BinomialTest,
            {"successes": 2, "trials": 10, "probability": 0.3},
            stats.binomtest(2, 10, 0.3),
        ),
    ],
)
def test_hypothesis_tests_match_scipy(kind: type[Node], inputs: dict, outcome: Outcome):
    assert_test(run(kind, **inputs), outcome)


@pytest.mark.parametrize(
    ("kind", "settings", "outcome"),
    [
        (nodes.OneWayANOVA, {}, stats.f_oneway(FIRST_SAMPLE, SECOND_SAMPLE, THIRD_SAMPLE)),
        (
            nodes.OneWayANOVA,
            {"method": "Welch"},
            stats.f_oneway(FIRST_SAMPLE, SECOND_SAMPLE, THIRD_SAMPLE, equal_var=False),
        ),
        (nodes.KruskalWallis, {}, stats.kruskal(FIRST_SAMPLE, SECOND_SAMPLE, THIRD_SAMPLE)),
        (nodes.Friedman, {}, stats.friedmanchisquare(FIRST_SAMPLE, SECOND_SAMPLE, THIRD_SAMPLE)),
        (
            nodes.Levene,
            {},
            stats.levene(FIRST_SAMPLE, SECOND_SAMPLE, THIRD_SAMPLE, center="median"),
        ),
        (
            nodes.Levene,
            {"center": "Mean"},
            stats.levene(FIRST_SAMPLE, SECOND_SAMPLE, THIRD_SAMPLE, center="mean"),
        ),
    ],
)
def test_all_group_rows_contribute(
    kind: type[nodes.OneWayANOVA | nodes.KruskalWallis | nodes.Friedman | nodes.Levene],
    settings: dict,
    outcome: Outcome,
):
    node = run(kind, **settings)
    if len(node.groups) == 2:
        node.graph.push(node, "groups")
    for row, observations in zip(node.groups, (FIRST_SAMPLE, SECOND_SAMPLE, THIRD_SAMPLE), strict=True):
        row.sample = observations
    node.graph.flush()
    assert_test(node, outcome)
    node.groups[-1].sample = None
    node.graph.flush()
    assert not node.graph.copy_failures()
    assert node.sent == {"statistic": None, "p_value": None}


@pytest.mark.parametrize(
    ("kind", "inputs", "error"),
    [
        (nodes.Percentile, {"array": []}, "at least 1 observation"),
        (nodes.StandardDeviation, {"array": [1]}, "at least two"),
        (nodes.Correlation, {"x": [1, 1, 1], "y": [2, 3, 4]}, "variation"),
        (nodes.Correlation, {"x": FIRST_SAMPLE, "y": SECOND_SAMPLE[:-1]}, "same length"),
        (nodes.PairedTTest, {"first_sample": [1, np.nan, 2], "second_sample": [3, 2, 1]}, "finite"),
        (
            nodes.MannWhitneyU,
            {"first_sample": ["1", "2"], "second_sample": SECOND_SAMPLE},
            "real numbers",
        ),
        (nodes.OneSampleTTest, {"array": [[1, 2], [3, 4]]}, "one-dimensional"),
        (nodes.ShapiroWilk, {"array": [0, 2]}, "at least 3"),
        (nodes.FisherExact, {"observed": [[0, 0], [1, 1]]}, "positive total"),
        (nodes.FisherExact, {"observed": [[2.5, 1], [2, 1]]}, "whole numbers"),
        (nodes.FisherExact, {"observed": [[2, 1, 2], [2, 1, 1]]}, "2 by 2"),
        (nodes.BinomialTest, {"successes": 0.5, "trials": 1}, "whole numbers"),
    ],
)
def test_invalid_data_clears_the_result_and_reports_the_error(kind: type[Node], inputs: dict, error: str):
    errors = []
    node = run(kind, failed=errors.append, **inputs)
    assert errors == [node.graph.copy_failures()[node, "update"]]
    assert error in errors[0]
    assert node.sent == dict.fromkeys(node.outputs)


def test_paired_results_clear_on_error_and_recover_through_wires():
    errors = []
    graph = Graph(failed=errors.append)
    first, second, test = graph.add(Array), graph.add(List), graph.add(nodes.PairedTTest)
    graph.connect(first, "out", test, "first_sample")
    graph.connect(second, "out", test, "second_sample")
    graph.send(first, "value", np.array(FIRST_SAMPLE))
    graph.send(second, "value", list(SECOND_SAMPLE))
    graph.play()
    graph.flush()
    assert_test(test, stats.ttest_rel(FIRST_SAMPLE, SECOND_SAMPLE))
    graph.send(second, "value", [3, 1])
    graph.flush()
    assert test.sent == {"statistic": None, "p_value": None}
    failure = graph.copy_failures()[test, "update"]
    assert "same length" in failure
    graph.send(second, "value", THIRD_SAMPLE)
    graph.flush()
    assert_test(test, stats.ttest_rel(FIRST_SAMPLE, THIRD_SAMPLE))
    graph.disconnect(second, "out", test, "second_sample")
    graph.flush()
    assert not graph.copy_failures()
    assert test.sent == {"statistic": None, "p_value": None}
    assert errors == [failure]
    assert errors[0].node is test


def test_goodness_of_fit_waits_for_expected_counts_on_a_wire():
    class Source(ld.Node):
        out = ld.Out(ld.Array)

    test = run(nodes.ChiSquareGoodnessOfFit, observed=[6, 4])
    graph = test.graph
    expected = graph.add(Source)
    assert_test(test, stats.chisquare([6, 4]))
    graph.connect(expected, "out", test, "expected")
    graph.flush()
    assert test.sent == {"statistic": None, "p_value": None}
    expected.out = np.array([7, 3])
    graph.flush()
    assert_test(test, stats.chisquare([6, 4], [7, 3]))
    expected.out = None
    graph.flush()
    assert test.sent == {"statistic": None, "p_value": None}
    graph.disconnect(expected, "out", test, "expected")
    graph.flush()
    assert_test(test, stats.chisquare([6, 4]))
