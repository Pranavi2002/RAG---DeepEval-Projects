from openai import OpenAI
from deepeval.metrics import (
    SummarizationMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    BiasMetric,
    ToxicityMetric,
    PromptAlignmentMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval import evaluate
from dotenv import load_dotenv
import os
from tabulate import tabulate  # for nice table output

# Load API key
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Your custom Readability Metric
class ReadabilityMetric(GEval):
    def __init__(self, **kwargs):
        if "criteria" not in kwargs:
            kwargs["criteria"] = "Evaluate grammar, clarity, and overall fluency of the summary."
        if "name" not in kwargs:
            kwargs["name"] = "ReadabilityMetric"
        if "evaluation_params" not in kwargs:
            kwargs["evaluation_params"] = [LLMTestCaseParams.ACTUAL_OUTPUT]
        super().__init__(**kwargs)

# Define metrics
metrics = [
    SummarizationMetric(),
    ContextualPrecisionMetric(),
    ContextualRecallMetric(),
    BiasMetric(),
    ToxicityMetric(),
    PromptAlignmentMetric(prompt_instructions="Summarize the text in 3 concise sentences, focusing on main points."),
    ReadabilityMetric(),
]

# Multiple input texts and expected summaries
input_data = [
    {
        "text": "OpenAI released GPT-5, the latest generation of its generative AI model, improving reasoning, multimodal understanding, and factual accuracy.",
        "expected": "OpenAI launched GPT-5 with enhanced reasoning and multimodal understanding. It is expected to improve factual accuracy in AI applications."
    },
    {
        "text": "GPT-5 introduces new safety systems that improve handling of complex prompts and reduce the risk of harmful outputs.",
        "expected": "GPT-5 has new safety mechanisms to better handle complex prompts and minimize harmful outputs."
    },
]

# Function to generate summary
def generate_summary(text: str, prompt: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a professional summarizer."},
            {"role": "user", "content": f"{prompt}\n\nText:\n{text}"},
        ],
    )
    return response.choices[0].message.content.strip()

# --- Table to store results and per-input metrics ---
table_data = []
all_test_results = []  # Collect all results for averaging

# Run evaluation for each input
for idx, item in enumerate(input_data, start=1):
    text = item["text"]
    expected_summary = item["expected"]
    prompt = "Summarize the text in 3 concise sentences, focusing on main points."

    # Generate summary
    generated_summary = generate_summary(text, prompt)

    # Create DeepEval test case
    test_case = LLMTestCase(
        input=text,
        actual_output=generated_summary,
        expected_output=expected_summary,
        prompt=prompt,
        retrieval_context=[text]
    )

    # Evaluate
    evaluation_result = evaluate([test_case], metrics=metrics)
    test_results_list = getattr(evaluation_result, "test_results", [evaluation_result])
    
    # Store for per-input average calculation
    all_test_results.append(test_results_list[0])  # There’s only one test case per evaluation

    # Extract metric results
    for test_result in test_results_list:
        for metric_data in getattr(test_result, "metrics_data", []):
            table_data.append([
                idx,
                metric_data.name,
                f"{metric_data.score:.2f}",
                "PASS" if metric_data.success else "FAIL",
                metric_data.reason
            ])

# Print table
print(tabulate(
    table_data,
    headers=["#Input", "Metric", "Score", "Result", "Reason"],
    tablefmt="grid"
))

# --- Compute per-input average scores ---
from statistics import mean

print("\n💡 Per-Input Average Scores:\n")
for idx, test_result in enumerate(all_test_results, start=1):
    metrics_scores = [metric_data.score for metric_data in getattr(test_result, "metrics_data", [])]
    if metrics_scores:
        avg_score = mean(metrics_scores)
        print(f"Input #{idx} Average Score across all metrics: {avg_score:.2f}")
    else:
        print(f"Input #{idx} has no metric scores.")