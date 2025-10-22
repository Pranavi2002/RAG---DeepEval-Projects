"""
Custom and built-in metrics for Reasoning Agent
"""

from deepeval.metrics import (
    ArgumentCorrectnessMetric,
    ToolCorrectnessMetric,
)
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams

# ✅ Built-in DeepEval metrics
ARGUMENT_CORRECTNESS = ArgumentCorrectnessMetric()
TOOL_CORRECTNESS = ToolCorrectnessMetric()

# ✅ Custom GEval-based metrics
class MathCorrectnessMetric(GEval):
    def __init__(self, **kwargs):
        if "criteria" not in kwargs:
            kwargs["criteria"] = "Evaluate whether the math/numeric calculations are correct."
        if "name" not in kwargs:
            kwargs["name"] = "MathCorrectnessMetric"
        if "evaluation_params" not in kwargs:
            kwargs["evaluation_params"] = [LLMTestCaseParams.ACTUAL_OUTPUT]
        super().__init__(**kwargs)


class ConsistencyMetric(GEval):
    def __init__(self, **kwargs):
        if "criteria" not in kwargs:
            kwargs["criteria"] = "Check if the output is consistent across multiple runs or repeated questions."
        if "name" not in kwargs:
            kwargs["name"] = "ConsistencyMetric"
        if "evaluation_params" not in kwargs:
            kwargs["evaluation_params"] = [LLMTestCaseParams.ACTUAL_OUTPUT]
        super().__init__(**kwargs)


class LogicMetric(GEval):
    def __init__(self, **kwargs):
        if "criteria" not in kwargs:
            kwargs["criteria"] = "Evaluate the logical reasoning and flow of the answer."
        if "name" not in kwargs:
            kwargs["name"] = "LogicMetric"
        if "evaluation_params" not in kwargs:
            kwargs["evaluation_params"] = [LLMTestCaseParams.ACTUAL_OUTPUT]
        super().__init__(**kwargs)


class CodeCorrectnessMetric(GEval):
    def __init__(self, **kwargs):
        if "criteria" not in kwargs:
            kwargs["criteria"] = (
                "Check if the provided code is correct, executes without errors, "
                "and produces the expected output."
            )
        if "name" not in kwargs:
            kwargs["name"] = "CodeCorrectnessMetric"
        if "evaluation_params" not in kwargs:
            kwargs["evaluation_params"] = [LLMTestCaseParams.ACTUAL_OUTPUT]
        super().__init__(**kwargs)