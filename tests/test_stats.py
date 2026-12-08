import numpy as np
import pytest
from PyQt6.QtCore import Qt
from scipy import stats

import labdag as ld
from labdag.graph import Graph
from labdag.plugins.default.functions import stats as nodes
from labdag.plugins.default.objects import Array, List
from labdag.tables import Table
from labdag.ui.window import Window


def run(kind, *, failed=None, **inputs):
    graph = Graph(failed=failed)
    node = graph.add(kind)
    for name, value in inputs.items():
        graph.send(node, name, value)
    graph.play()
    graph.flush()
    return node


def assert_test(node, result):
    assert not node.graph.failures()
    assert node.sent == pytest.approx({"statistic": result.statistic, "p_value": result.pvalue})


def test_stats_search_adds_nodes_from_the_functions_menu(app):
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
        assert match.text() == title
        assert match.data(Qt.ItemDataRole.AccessibleDescriptionRole) == "Functions / Stats"
        window.search.choose(match)
        assert type(window.scene.graph.nodes[-1]) is kind
        assert window.scene.title(window.scene.graph.nodes[-1]) == title
    window.close()


def test_percentiles_and_sd_recompute_on_the_same_wire():
    graph = Graph()
    source, percentile, rank, sd = (
        graph.add(kind)
        for kind in (List, nodes.Percentile, nodes.PercentileRank, nodes.StandardDeviation)
    )
    for node in (percentile, rank, sd):
        graph.connect(source, "out", node, "array")
    source.value = [[1, 2], [2, 7]]
    rank.score = 2
    graph.play()
    graph.flush()
    assert not graph.failures()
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


A = [2, 5, 3, 7, 9, 4]
B = np.array([5, 2, 6, 3, 8, 9])
C = [4, 8, 4, 5, 7, 12]


@pytest.mark.parametrize(
    "method, reference",
    [
        ("Pearson", stats.pearsonr),
        ("Spearman", stats.spearmanr),
        ("Kendall", stats.kendalltau),
    ],
)
def test_correlation_coefficient_and_directional_p_value(method, reference):
    node = run(nodes.Correlation, x=A, y=B, method=method, alternative="greater")
    assert_test(node, reference(A, B, alternative="greater"))


@pytest.mark.parametrize(
    "kind, inputs, result",
    [
        (nodes.OneSampleTTest, {"array": A, "mean": 4}, stats.ttest_1samp(A, 4)),
        (nodes.IndependentTTest, {"a": A, "b": B[:3]}, stats.ttest_ind(A, B[:3], equal_var=False)),
        (
            nodes.IndependentTTest,
            {"a": A, "b": B[:3], "method": "Student"},
            stats.ttest_ind(A, B[:3], equal_var=True),
        ),
        (nodes.PairedTTest, {"a": np.uint8(A), "b": np.uint8(B)}, stats.ttest_rel(A, B)),
        (nodes.MannWhitneyU, {"a": A, "b": B[:4]}, stats.mannwhitneyu(A, B[:4])),
        (
            nodes.WilcoxonSignedRank,
            {"a": np.uint8(A), "b": np.uint8(B), "alternative": "less"},
            stats.wilcoxon(A, B, alternative="less"),
        ),
        (nodes.KolmogorovSmirnov, {"a": A, "b": B}, stats.ks_2samp(A, B)),
        (nodes.ShapiroWilk, {"array": A}, stats.shapiro(A)),
        (nodes.ChiSquareGoodnessOfFit, {"observed": A}, stats.chisquare(A)),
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
def test_hypothesis_tests(kind, inputs, result):
    assert_test(run(kind, **inputs), result)


@pytest.mark.parametrize(
    "kind, settings, result",
    [
        (nodes.OneWayANOVA, {}, stats.f_oneway(A, B, C)),
        (nodes.OneWayANOVA, {"method": "Welch"}, stats.f_oneway(A, B, C, equal_var=False)),
        (nodes.KruskalWallis, {}, stats.kruskal(A, B, C)),
        (nodes.Friedman, {}, stats.friedmanchisquare(A, B, C)),
        (nodes.Levene, {}, stats.levene(A, B, C, center="median")),
        (nodes.Levene, {"center": "Mean"}, stats.levene(A, B, C, center="mean")),
    ],
)
def test_all_group_rows_contribute(kind, settings, result):
    node = run(kind, **settings)
    if len(node.groups) == 2:
        node.graph.push(node, "groups")
    for row, data in zip(node.groups, (A, B, C), strict=True):
        row.sample = data
    node.graph.flush()
    assert_test(node, result)
    node.groups[-1].sample = None
    node.graph.flush()
    assert not node.graph.failures()
    assert node.sent == {"statistic": None, "p_value": None}


@pytest.mark.parametrize(
    "kind, inputs, error",
    [
        (nodes.Percentile, {"array": []}, "at least 1 observation"),
        (nodes.StandardDeviation, {"array": [1]}, "at least two"),
        (nodes.Correlation, {"x": [1, 1, 1], "y": [2, 3, 4]}, "variation"),
        (nodes.Correlation, {"x": A, "y": B[:-1]}, "same length"),
        (nodes.PairedTTest, {"a": [1, np.nan, 2], "b": [3, 2, 1]}, "finite"),
        (nodes.MannWhitneyU, {"a": ["1", "2"], "b": B}, "real numbers"),
        (nodes.OneSampleTTest, {"array": [[1, 2], [3, 4]]}, "one-dimensional"),
        (nodes.ShapiroWilk, {"array": [0, 2]}, "at least 3"),
        (nodes.FisherExact, {"observed": [[0, 0], [1, 1]]}, "positive total"),
        (nodes.FisherExact, {"observed": [[2.5, 1], [2, 1]]}, "whole numbers"),
        (nodes.FisherExact, {"observed": [[2, 1, 2], [2, 1, 1]]}, "2 by 2"),
        (nodes.BinomialTest, {"successes": 0.5, "trials": 1}, "whole numbers"),
    ],
)
def test_invalid_data_clears_the_result_and_reports_the_error(kind, inputs, error):
    errors = []
    node = run(kind, failed=errors.append, **inputs)
    assert errors == [node.graph.failures()[node, "update"]] and error in errors[0]
    assert node.sent == dict.fromkeys(node.outputs)


def test_paired_results_clear_on_error_and_recover_through_wires():
    errors = []
    graph = Graph(failed=errors.append)
    a, b, test = (graph.add(kind) for kind in (Array, List, nodes.PairedTTest))
    graph.connect(a, "out", test, "a")
    graph.connect(b, "out", test, "b")
    a.value, b.value = np.array(A), list(B)
    graph.play()
    graph.flush()
    assert_test(test, stats.ttest_rel(A, B))
    b.value = [3, 1]
    graph.flush()
    assert test.sent == {"statistic": None, "p_value": None}
    failure = graph.failures()[test, "update"]
    assert "same length" in failure
    b.value = C
    graph.flush()
    assert_test(test, stats.ttest_rel(A, C))
    graph.disconnect(b, "out", test, "b")
    graph.flush()
    assert not graph.failures()
    assert test.sent == {"statistic": None, "p_value": None}
    assert errors == [failure] and errors[0].node is test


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
