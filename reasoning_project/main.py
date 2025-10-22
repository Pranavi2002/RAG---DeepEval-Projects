"""
Main script: Run Reasoning Agent and evaluate outputs
"""

from agent import reasoning_agent
from evaluation import evaluate_queries
from tabulate import tabulate

# Example queries and expected outputs (can be expanded)
test_inputs = [
    {
        "input": "Calculate 25 * 16 and explain the steps.",
        "expected_output": "25 * 16 = 400. Step: Multiply 25 by 16."
    },
    {
        "input": "Write a Python function to check if a number is prime.",
        "expected_output": (
            "def is_prime(n):\n"
            "    if n < 2: return False\n"
            "    for i in range(2, int(n**0.5)+1):\n"
            "        if n % i == 0:\n"
            "            return False\n"
            "    return True"
        )
    },
    {
        "input": "If all humans are mortal and Socrates is human, is Socrates mortal?",
        "expected_output": "Yes, Socrates is mortal because he is human and all humans are mortal."
    },
]

# Generate agent outputs
for case in test_inputs:
    case["actual_output"] = reasoning_agent(case["input"])

# Evaluate
results = evaluate_queries(test_inputs)

# Display results in tabular format
table_data = []
for idx, test_case_result in enumerate(getattr(results, "test_results", results), start=1):
    metrics_data = getattr(test_case_result, "metrics_data", [])
    for metric_data in metrics_data:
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

# Calculate per-input average score
from statistics import mean

print("\n💡 Per-Input Average Scores:\n")
for idx, test_case_result in enumerate(getattr(results, "test_results", results), start=1):
    metrics_scores = [metric_data.score for metric_data in getattr(test_case_result, "metrics_data", [])]
    if metrics_scores:
        avg_score = mean(metrics_scores)
        print(f"Input #{idx} Average Score across all metrics: {avg_score:.2f}")
    else:
        print(f"Input #{idx} has no metric scores.")