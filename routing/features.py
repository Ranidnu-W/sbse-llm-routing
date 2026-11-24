"""Turns a coding prompt into a few simple numbers the router rules can use.

Only the prompt text is used here. Nothing about the model answers, test results
or costs is allowed in, otherwise the router would be cheating.
"""
import math
import re


def constraints_part(question):
    """Returns the part of the question that has the input limits.

    LeetCode and AtCoder problems have a "Constraints" section. Codeforces
    problems put the limits in the "Input" section. If neither is found we just
    use the whole question.
    """
    start = question.find("Constraints")
    if start == -1:
        start = question.find("Input")
    if start == -1:
        return question
    return question[start:]


def max_value_log10(text):
    """Biggest number mentioned in the text, as a power of 10.

    Handles both "10^5" style and plain numbers like "200000".
    Capped at 18 so one weird huge number doesn't matter too much.
    """
    biggest = 0.0

    # numbers written like 10^5 or 10^{18}
    for match in re.finditer(r"10\s*\^\s*\{?\s*(\d+)", text):
        biggest = max(biggest, float(match.group(1)))

    # remove those so the "10" and the exponent are not counted again
    text = re.sub(r"10\s*\^\s*\{?\s*\d+\}?", " ", text)

    for match in re.finditer(r"\d+", text):
        digits = match.group(0)
        if len(digits) > 18:
            continue
        number = int(digits)
        if number > 0:
            biggest = max(biggest, math.log10(number))

    return min(biggest, 18.0)


def compute_features(question, prompt):
    """Feature values for one problem.

    question is the problem statement, prompt is the full text that was sent to
    the model (statement plus format instructions and maybe starter code).
    """
    features = {}
    features["n_chars"] = len(question)
    features["max_value_log10"] = round(max_value_log10(constraints_part(question)), 3)

    if "class Solution" in prompt:
        features["has_starter_code"] = 1
    else:
        features["has_starter_code"] = 0

    features["n_examples"] = len(re.findall(r"Example \d|Sample Input \d", question))

    if re.search(r"modulo|998244353|10\^9\s*\+\s*7|10\^\{9\}\s*\+\s*7", question):
        features["mentions_modulo"] = 1
    else:
        features["mentions_modulo"] = 0

    if re.search(r"\b(graph|tree|vertex|vertices|edges?|nodes?)\b", question, re.IGNORECASE):
        features["mentions_graph"] = 1
    else:
        features["mentions_graph"] = 0

    if re.search(r"\bquer(y|ies)\b", question, re.IGNORECASE):
        features["mentions_queries"] = 1
    else:
        features["mentions_queries"] = 0

    return features
