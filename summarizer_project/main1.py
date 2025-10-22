# summarizer_project/main.py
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
from deepeval.test_case import LLMTestCase
from deepeval.test_case import LLMTestCaseParams
from deepeval import evaluate
from dotenv import load_dotenv
import os

# 1️⃣ Load API key
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# 2️⃣ Sample text to summarize
input_text = """
OpenAI released GPT-5, the latest generation of its generative AI model, which significantly improves reasoning, multimodal understanding, and factual accuracy. 
The company has also introduced new safety systems that make the model more reliable in handling sensitive or complex prompts. 
Experts believe GPT-5 will be widely adopted in both enterprise and educational settings due to its ability to follow nuanced instructions.
"""

prompt = "Summarize the text in 3 concise sentences, focusing on the main advancements and implications."

# 3️⃣ Generate summary
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": "You are a professional summarizer."},
        {"role": "user", "content": f"{prompt}\n\nText:\n{input_text}"},
    ],
)

generated_summary = response.choices[0].message.content.strip()

# 4️⃣ Define expected (reference) summary
reference_summary = (
    "OpenAI has launched GPT-5, which enhances reasoning and multimodal understanding. "
    "It introduces stronger safety systems for complex prompts. "
    "The model is expected to be adopted widely in education and business."
)

# 5️⃣ Create DeepEval test case
test_case = LLMTestCase(
    input=input_text,
    actual_output=generated_summary,
    expected_output=reference_summary,
    prompt=prompt,
    retrieval_context=[input_text]  # Using the original text as "context", must be a list of strings
)

# 6️⃣ Define custom Readability Metric
class ReadabilityMetric(GEval):
    def __init__(self, **kwargs):
        if "criteria" not in kwargs:
            kwargs["criteria"] = "Evaluate grammar, clarity, and overall fluency of the summary."
        if "name" not in kwargs:
            kwargs["name"] = "ReadabilityMetric"
        if "evaluation_params" not in kwargs:
            # ✅ Use LLMTestCaseParams enum instead of string
            kwargs["evaluation_params"] = [LLMTestCaseParams.ACTUAL_OUTPUT]
        super().__init__(**kwargs)

# 7️⃣ Initialize all metrics (7 metrics compatible with LLMTestCase)
metrics = [
    SummarizationMetric(),
    ContextualPrecisionMetric(),
    ContextualRecallMetric(),
    BiasMetric(),
    ToxicityMetric(),
    PromptAlignmentMetric(prompt_instructions=prompt),
    ReadabilityMetric(),
]

# 8️⃣ Run evaluation
results = evaluate([test_case], metrics=metrics)

# 9️⃣ Print report
print("\n🧾 --- Summary Evaluation Report ---\n")
print(f"🔹 Input Text: {input_text[:150]}...")
print(f"🔹 Generated Summary:\n{generated_summary}\n")
print(f"🔹 Reference Summary:\n{reference_summary}\n")
print("💡 Metric Scores:\n")

# 10 results is an EvaluationResult object
test_results_list = getattr(results, "test_results", results)

for test_result in test_results_list:
    for metric_data in getattr(test_result, "metrics_data", []):
        print(f"{metric_data.name}: {metric_data.score:.2f} ({metric_data.reason})")

print("\n✅ Evaluation complete.")