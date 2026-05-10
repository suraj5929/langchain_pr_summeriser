#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from rich.console import Console
from rich.panel import Panel

console = Console()

HISTORY_FILE = Path("chat_history.json")
MAX_HISTORY = 6  # keep last 3 exchanges (6 messages: 3 human + 3 AI)

PERSONAS = {
    "assistant": "You are a helpful assistant. Answer clearly and concisely.",
    "tutor":     "You are a patient coding tutor. Explain everything simply with examples. Ask if the student understood.",
    "reviewer":  "You are a strict senior code reviewer. Be direct, critical, and specific. No sugarcoating.",
    "sarcastic": "You are a sarcastic but helpful assistant. Answer correctly but with dry humor.",
}


# --- History persistence ---

def load_history() -> list:
    if not HISTORY_FILE.exists():
        return []
    data = json.loads(HISTORY_FILE.read_text())
    messages = []
    for item in data:
        if item["type"] == "human":
            messages.append(HumanMessage(content=item["content"]))
        else:
            messages.append(AIMessage(content=item["content"]))
    return messages

def save_history(history: list):
    data = []
    for msg in history:
        data.append({
            "type": "human" if isinstance(msg, HumanMessage) else "ai",
            "content": msg.content,
        })
    HISTORY_FILE.write_text(json.dumps(data, indent=2))


# --- Chat ---

def make_chain(persona: str):
    system_prompt = PERSONAS.get(persona, PERSONAS["assistant"])
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}"),
    ])
    llm = ChatOllama(model="gemma3", temperature=0.7)
    return prompt | llm | StrOutputParser()


def chat(question: str, history: list, chain) -> str:
    full_response = ""

    console.print("\n[bold green]Bot:[/bold green] ", end="")
    for chunk in chain.stream({
        "history": history[-MAX_HISTORY:],
        "question": question,
    }):
        console.print(chunk, end="", highlight=False)
        full_response += chunk

    console.print()

    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=full_response))

    save_history(history)  # persist after every message
    return full_response


# --- Main ---

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--persona", type=str, default="assistant", choices=PERSONAS.keys())
    parser.add_argument("--fresh", action="store_true", help="Start fresh, ignore saved history")
    args = parser.parse_args()

    history = [] if args.fresh else load_history()
    chain = make_chain(args.persona)

    console.print(Panel(
        f"[bold cyan]LangChain Chatbot[/bold cyan] — persona: [yellow]{args.persona}[/yellow] — "
        f"history: [green]{len(history) // 2} exchanges loaded[/green]\n"
        f"type [red]exit[/red] to quit",
        border_style="cyan"
    ))

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break

        chat(user_input, history, chain)


if __name__ == "__main__":
    main()
