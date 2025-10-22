# chatbot interaction + evaluation script

# main.py
from openai import OpenAI
from dotenv import load_dotenv
import os
from evaluation import evaluate_chat_response
from tabulate import tabulate

# Load OpenAI API key
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def chat():
    print("💬 Chatbot (type 'exit' to quit)")
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() == "exit":
            break

        # Generate GPT response
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful chatbot."},
                {"role": "user", "content": user_input}
            ],
        )
        bot_response = response.choices[0].message.content.strip()
        print(f"Bot: {bot_response}")

        # Evaluate response
        results = evaluate_chat_response(user_input, bot_response)
        table_data = []
        for test_result in getattr(results, "test_results", results):
            for metric_data in getattr(test_result, "metrics_data", []):
                table_data.append([
                    metric_data.name,
                    f"{metric_data.score:.2f}",
                    "PASS" if metric_data.success else "FAIL",
                    metric_data.reason
                ])
        print("\n💡 Metric Scores:")
        if table_data:
            print(tabulate(table_data, headers=["Metric", "Score", "Result", "Reason"], tablefmt="grid"))
        else:
            print("No metrics returned for this response.")

if __name__ == "__main__":
    chat()