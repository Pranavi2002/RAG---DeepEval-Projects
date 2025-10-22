# repeating the same question in the same conversation should now 
# return metrics almost instantly
# asynchronous sequential metrics version

import os
import asyncio
from dotenv import load_dotenv
from openai import AsyncOpenAI
from evaluation import evaluate_conversation_turn
from tabulate import tabulate

# Load API key
load_dotenv()
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Cache for both responses and metrics
chat_cache = {}

async def display_metrics(results):
    """Display metrics one by one with small delay."""
    print("\n💡 Metric Scores:")
    table_data = []
    for test_result in getattr(results, "test_results", results):
        for metric_data in getattr(test_result, "metrics_data", []):
            await asyncio.sleep(0.5)  # small pause between metrics
            table_data.append([
                metric_data.name,
                f"{metric_data.score:.2f}",
                "PASS" if metric_data.success else "FAIL",
                metric_data.reason
            ])
            print(tabulate(
                [table_data[-1]],
                headers=["Metric", "Score", "Result", "Reason"],
                tablefmt="grid"
            ))

async def chat():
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
            bot_response = chat_cache[cache_key]["response"]
            results = chat_cache[cache_key]["metrics"]
            print("\n💡 Using cached response & metrics")
        else:
            # Generate GPT response first (fast)
            response = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages
            )
            bot_response = response.choices[0].message.content.strip()
            print(f"\nBot: {bot_response}")

            # Evaluate metrics asynchronously but sequentially
            print("\n⚙️ Evaluating metrics...")
            results = await asyncio.to_thread(
                evaluate_conversation_turn, user_input, bot_response, conversation_context
            )

            # Cache both response & metrics
            chat_cache[cache_key] = {"response": bot_response, "metrics": results}

            # Display metrics gradually
            await display_metrics(results)

        # Append current turn to context
        conversation_context.append(user_input)
        conversation_context.append(bot_response)

if __name__ == "__main__":
    asyncio.run(chat())