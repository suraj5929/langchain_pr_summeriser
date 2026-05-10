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


# Chain 2 — What to test
testing_prompt = ChatPromptTemplate.from_template("""
You are a QA engineer. Given this PR diff, list what a reviewer MUST test
before approving. Be specific — name actual scenarios, edge cases, and
inputs to try. No generic advice.

Diff:
{diff}

Format as a numbered list. Max 8 items.
""")

def testing_chain(llm):
    return testing_prompt | llm | StrOutputParser()


# Chain 3 — Concerns and red flags
concerns_prompt = ChatPromptTemplate.from_template("""
You are a security-conscious senior engineer. Review this diff for:
- Security vulnerabilities
- Performance issues
- Breaking changes
- Bad practices or code smells

Diff:
{diff}

If no concerns, say "No major concerns found."
Format as bullet points. Be direct and specific.
""")

def concerns_chain(llm):
    return concerns_prompt | llm | StrOutputParser()


# Chain 4 — Architecture review
archetech_prompt = ChatPromptTemplate.from_template("""
You are a software architect reviewing a pull request diff.
Check if any existing systems are breaking or not.

Diff:
{diff}

Format as a numbered list. Max 8 items.
""")

def archetech_chain(llm):
    return archetech_prompt | llm | StrOutputParser()
