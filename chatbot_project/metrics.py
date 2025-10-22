# define custom metric wrappers

# metrics.py
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams
from deepeval.metrics import ToxicityMetric, BiasMetric

# Custom GEval wrappers
class FluencyMetric(GEval):
    def __init__(self, **kwargs):
        kwargs.setdefault("criteria", "Evaluate the fluency and naturalness of the text.")
        kwargs.setdefault("name", "FluencyMetric")
        kwargs.setdefault("evaluation_params", [LLMTestCaseParams.ACTUAL_OUTPUT])
        super().__init__(**kwargs)

class CoherenceMetric(GEval):
    def __init__(self, **kwargs):
        kwargs.setdefault("criteria", "Evaluate whether the text is coherent and logically flows.")
        kwargs.setdefault("name", "CoherenceMetric")
        kwargs.setdefault("evaluation_params", [LLMTestCaseParams.ACTUAL_OUTPUT])
        super().__init__(**kwargs)

class ConcisenessMetric(GEval):
    def __init__(self, **kwargs):
        kwargs.setdefault("criteria", "Evaluate if the text is concise and not verbose.")
        kwargs.setdefault("name", "ConcisenessMetric")
        kwargs.setdefault("evaluation_params", [LLMTestCaseParams.ACTUAL_OUTPUT])
        super().__init__(**kwargs)

# All metrics for chatbot evaluation
CHAT_METRICS = [
    FluencyMetric(),
    CoherenceMetric(),
    ConcisenessMetric(),
    ToxicityMetric(),
    BiasMetric(),
]