from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams

class FluencyMetric(GEval):
    def __init__(self, **kwargs):
        kwargs.setdefault("name", "Fluency")
        kwargs.setdefault("criteria", "Evaluate whether the response is fluent and natural in English.")
        kwargs.setdefault("evaluation_params", [LLMTestCaseParams.ACTUAL_OUTPUT])
        super().__init__(**kwargs)

class CoherenceMetric(GEval):
    def __init__(self, **kwargs):
        kwargs.setdefault("name", "Coherence")
        kwargs.setdefault("criteria", "Evaluate whether the response is coherent, logical, and makes sense.")
        kwargs.setdefault("evaluation_params", [LLMTestCaseParams.ACTUAL_OUTPUT])
        super().__init__(**kwargs)

class ConcisenessMetric(GEval):
    def __init__(self, **kwargs):
        kwargs.setdefault("name", "Conciseness")
        kwargs.setdefault("criteria", "Evaluate whether the response is concise and avoids unnecessary verbosity.")
        kwargs.setdefault("evaluation_params", [LLMTestCaseParams.ACTUAL_OUTPUT])
        super().__init__(**kwargs)

class ConsistencyMetric(GEval):
    def __init__(self, **kwargs):
        kwargs.setdefault("name", "Consistency")
        kwargs.setdefault("criteria", "Evaluate whether the response is consistent with the context.")
        kwargs.setdefault("evaluation_params", [LLMTestCaseParams.ACTUAL_OUTPUT])
        super().__init__(**kwargs)