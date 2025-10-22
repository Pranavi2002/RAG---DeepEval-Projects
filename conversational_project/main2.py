# repeating the same question in the same conversation should now 
# return metrics almost instantly

# syncronous approach

import os
from dotenv import load_dotenv
from openai import OpenAI
from evaluation import evaluate_conversation_turn
from tabulate import tabulate

# Load API key
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Cache for both responses and metrics
chat_cache = {}

def chat():
    conversation_context = []  # stores all previous turns
    print("💬 Conversational Bot (type 'exit' to quit)")

    while True:
        user_input = input("\nYou: ")
        if user_input.lower() == "exit":
            break

        # Prepare full message history for GPT
        messages = [{"role": "system", "content": "You are a helpful chatbot."}]
        for i, msg in enumerate(conversation_context):
            role = "user" if i % 2 == 0 else "assistant"
            messages.append({"role": role, "content": msg})
        messages.append({"role": "user", "content": user_input})

        # Use conversation context + user input as cache key
        cache_key = (tuple(conversation_context), user_input)

        if cache_key in chat_cache:
            # Retrieve both response and metrics from cache
            bot_response = chat_cache[cache_key]["response"]
            results = chat_cache[cache_key]["metrics"]
            print("\n💡 Using cached response & metrics")
        else:
            # Generate GPT response
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages
            )
            bot_response = response.choices[0].message.content.strip()

            # Evaluate metrics
            results = evaluate_conversation_turn(user_input, bot_response, conversation_context)

            # Store both in cache
            chat_cache[cache_key] = {"response": bot_response, "metrics": results}

        # Append current turn to context
        conversation_context.append(user_input)
        conversation_context.append(bot_response)

        print(f"Bot: {bot_response}")

        # Display metrics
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