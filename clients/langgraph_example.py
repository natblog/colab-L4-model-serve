"""Minimal LangGraph + ChatOpenAI example pointing at your Colab llama.cpp Cloudflare endpoint.

Install dependencies:
    pip install langchain-openai langgraph langchain-core
"""
import os
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


def main() -> None:
    base_url = os.environ["COLAB_LLAMA_BASE_URL"]  # e.g. https://xxxx.trycloudflare.com/v1
    api_key = os.environ["COLAB_LLAMA_API_KEY"]    # e.g. sk-mycolabai-...
    model = os.environ.get("COLAB_LLAMA_MODEL", "gemma4-12b-fast")

    llm = ChatOpenAI(base_url=base_url, api_key=api_key, model=model, temperature=0.0)
    agent = create_react_agent(llm, tools=[multiply])
    result = agent.invoke({"messages": [("user", "What is 17 * 23? Use the multiply tool.")]})
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
