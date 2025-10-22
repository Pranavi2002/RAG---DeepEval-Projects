"""
Reasoning / Code Assistant
Handles query input and returns responses
"""

from openai import OpenAI
import os
from dotenv import load_dotenv

# Load OpenAI API key
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def reasoning_agent(query: str) -> str:
    """
    Main agent function: takes a query (logic/math/code) and returns a response.
    """
    system_prompt = "You are a professional reasoning and coding assistant. Answer precisely and correctly."
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query}
        ],
    )
    return response.choices[0].message.content.strip()