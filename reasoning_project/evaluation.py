"""
Evaluation wrapper using DeepEval
"""

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from metrics import (
    ARGUMENT_CORRECTNESS,
    TOOL_CORRECTNESS,
    MathCorrectnessMetric,
    ConsistencyMetric,
    LogicMetric,
    CodeCorrectnessMetric
)

# Metrics list
METRICS = [
    ARGUMENT_CORRECTNESS,
    TOOL_CORRECTNESS,
    MathCorrectnessMetric(),
    ConsistencyMetric(),
    LogicMetric(),
    CodeCorrectnessMetric(),
]

def evaluate_queries(test_cases):
    """
    Evaluate multiple queries using DeepEval metrics.
    test_cases: List of dicts with keys: 'input', 'actual_output', 'expected_output'
    Returns: list of DeepEval evaluation results
    """
    deepeval_test_cases = []
    for case in test_cases:
        deepeval_test_cases.append(
            LLMTestCase(
                input=case["input"],
                actual_output=case["actual_output"],
                expected_output=case.get("expected_output", None),
                retrieval_context=[case["input"]],
                tools_called=[],       # actual tools model used, required for ArgumentCorrectnessMetric
                expected_tools=[]      # tools the model was expected to use, required for TotalCorrectnessMetric
            )
        )

    results = evaluate(deepeval_test_cases, METRICS)
    return results