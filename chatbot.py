#!/usr/bin/env python3
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from rich.console import Console
from rich.panel import Panel

console = Console()

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Answer clearly and concisely."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])

llm = ChatOllama(model="gemma3", temperature=0.7)
chain = prompt | llm | StrOutputParser()

history = []
MAX_HISTORY = 6  # keep last 3 exchanges (6 messages: 3 human + 3 AI)

def chat(question: str) -> str:
    response = chain.invoke({
        "history": history[-MAX_HISTORY:],  # only send last 6 messages
        "question": question,
    })
    history.append(HumanMessage(content=question))
    history.append(AIMessage(content=response))
    return response

def main():
    console.print(Panel(
        "[bold cyan]LangChain Chatbot[/bold cyan] — type [yellow]exit[/yellow] to quit",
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
        response = chat(user_input)
        console.print(f"\n[bold green]Bot:[/bold green] {response}")

if __name__ == "__main__":
    main()
