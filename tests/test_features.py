import config
from routing.features import compute_features, constraints_part, max_value_log10


def test_power_of_ten_is_read():
    assert max_value_log10("1 <= n <= 10^5") == 5
    assert max_value_log10("1 \\leq n \\leq 10^{18}") == 18


def test_plain_numbers_are_read():
    assert round(max_value_log10("1 <= n <= 100000"), 3) == 5
    assert max_value_log10("no numbers here") == 0


def test_huge_values_are_capped():
    assert max_value_log10("n <= 10^100") == 18


def test_constraints_part_skips_the_story():
    text = "Alice has 1000000 apples.\nConstraints:\n1 <= n <= 50"
    assert constraints_part(text).startswith("Constraints")


def test_starter_code_and_keywords():
    prompt = "### Format:\n```python\nclass Solution:\n    def f(self):\n```"
    question = "Given a tree with n nodes, answer the queries. Print it modulo 998244353."
    f = compute_features(question, prompt)
    assert f["has_starter_code"] == 1
    assert f["mentions_graph"] == 1
    assert f["mentions_queries"] == 1
    assert f["mentions_modulo"] == 1


def test_only_the_listed_features_come_out():
    # the router may only use these, and none of them is about answers or cost
    f = compute_features("Example 1: x", "prompt")
    assert sorted(f.keys()) == sorted(config.FEATURES)
    for name in f:
        assert "score" not in name and "cost" not in name and "token" not in name
