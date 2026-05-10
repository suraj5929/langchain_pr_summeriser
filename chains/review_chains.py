from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


def get_llm(model: str = "gemma3", temperature: float = 0):
    return ChatOllama(model=model, temperature=temperature)


# Chain 1 — Summarize what changed
summary_prompt = ChatPromptTemplate.from_template("""
You are a senior software engineer reviewing a pull request diff.

Analyze the following diff and provide:
1. A one-line summary of the PR (what it does)
2. Files changed and why
3. Key logic changes in plain English (no jargon)

Diff:
{diff}

Be concise. Max 150 words.
""")

def summary_chain(llm):
    return summary_prompt | llm | StrOutputParser()
