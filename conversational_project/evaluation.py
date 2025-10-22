from metrics import FluencyMetric, CoherenceMetric, ConcisenessMetric, ConsistencyMetric
from deepeval.metrics import ToxicityMetric, BiasMetric, ConversationCompletenessMetric
from deepeval.test_case import LLMTestCase
from deepeval import evaluate

# Metrics for conversational evaluation
CONVERSATION_METRICS = [
    FluencyMetric(),
    CoherenceMetric(),
    ConcisenessMetric(),
    ToxicityMetric(),
    BiasMetric(),
    ConsistencyMetric(),
    # ConversationCompletenessMetric()
]

def evaluate_conversation_turn(user_input, bot_response, conversation_context=None):
    """
    Wraps a single conversation turn in a test case and evaluates metrics.
    conversation_context: list of previous turns (optional)
    """
    # Ensure conversation_context is always a list
    context = conversation_context if conversation_context is not None else []

    # Create test case with optional context
    test_case = LLMTestCase(
        input=user_input,
        actual_output=bot_response,
        expected_output=None,
        retrieval_context=context
    )

    # Evaluate using all metrics
    return evaluate([test_case], CONVERSATION_METRICS)