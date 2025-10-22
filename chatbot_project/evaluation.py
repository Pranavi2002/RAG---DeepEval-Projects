# Handles evaluating a user query with multiple metrics

# evaluation.py
from deepeval.test_case import LLMTestCase
from deepeval import evaluate
from metrics import CHAT_METRICS

def evaluate_chat_response(user_input, bot_response):
    """
    Wraps user input and bot response in a DeepEval test case and evaluates metrics.
    """
    test_case = LLMTestCase(
        input=user_input,
        actual_output=bot_response,
        expected_output=None  # Optional reference, can be None
    )
    return evaluate([test_case], CHAT_METRICS)