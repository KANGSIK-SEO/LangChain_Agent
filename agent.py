"""Run the 3-step pipeline with a LangChain tool-calling agent.

Wikimedia Commons forgery image -> CNN 2-feature extraction
-> IBM Quantum analysis.
"""

import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

import state
from tools import download_forgery_image, extract_cnn_features, quantum_analyze

load_dotenv("/Users/kangsikseo/Desktop/.env")

SYSTEM_PROMPT = """You are an agent that must, in this exact order:
1. Call download_forgery_image (no arguments) to fetch one forgery-related image.
   Take the saved file path from its output.
2. Call extract_cnn_features with that exact file path to get 'feature_1,feature_2'.
3. Call quantum_analyze with that exact 'feature_1,feature_2' string.
Then write a short final summary (2-4 sentences, Korean) covering: which image was
downloaded, the two CNN features, and the IBM Quantum Platform measurement result
and heuristic verdict. Always call all three tools, in order, before answering.
"""  # noqa: E501


def build_agent():
    """Connect the EXAONE chat model to the three pipeline tools."""
    llm = ChatOpenAI(
        model="k-exaone",
        api_key=os.environ["EXAONE_API_KEY"],
        base_url=os.environ["EXAONE_BASE_URL"],
        temperature=0,
    )

    tools = [download_forgery_image, extract_cnn_features, quantum_analyze]

    return create_agent(model=llm, tools=tools, system_prompt=SYSTEM_PROMPT)


def run_pipeline() -> str:
    """Run the whole pipeline once and return the final summary.

    Progress, the result and errors are recorded in ``state`` for the web UI.
    """
    state.reset()
    try:
        agent = build_agent()
        state.log("에이전트 시작 (LLM: EXAONE k-exaone)")
        result = agent.invoke(
            {
                "messages": [
                    (
                        "user",
                        (
                            "Wikimedia Commons의 위작(forgery) 이미지 1장을 "
                            "분석 파이프라인에 태워줘."
                        ),
                    )
                ]
            },
            {"recursion_limit": 25},
        )
        final = result["messages"][-1].content
        state.finish(final)
        return final
    except Exception as exc:  # noqa: BLE001
        state.fail(str(exc))
        raise


if __name__ == "__main__":
    print(run_pipeline())
