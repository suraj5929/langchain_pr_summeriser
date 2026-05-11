# LangChain Learning Projects

A hands-on LangChain learning repo built with local Ollama — zero API cost.

Two projects built progressively, each introducing new LangChain concepts.

-----

## Projects

### 1. PR Summarizer (`main.py`)
Takes any Git PR diff and runs it through 4 AI chains — each with a different expert persona.

| Chain | Persona | Output |
|---|---|---|
| Summary | Senior engineer | What changed, in plain English |
| Testing | QA engineer | What to test before approving |
| Concerns | Security engineer | Red flags and bad practices |
| Architect | Software architect | Is anything existing breaking |

```bash
python3 main.py                     # uses sample diff
python3 main.py --diff my.diff      # your own diff
python3 main.py --model mistral     # switch model
```

### 2. Chatbot (`chatbot.py`)
Terminal chatbot with streaming, memory, persistent history, and switchable personas.

```bash
python3 chatbot.py                        # default assistant
python3 chatbot.py --persona tutor        # patient coding teacher
python3 chatbot.py --persona reviewer     # strict code reviewer
python3 chatbot.py --persona sarcastic    # dry humor
python3 chatbot.py --fresh                # start fresh session
```

---

## LangChain Concepts Covered

| Concept | Where |
|---|---|
| `ChatOllama` | Connect to local Ollama model |
| `ChatPromptTemplate` | Prompt with `{variable}` slots |
| `MessagesPlaceholder` | Inject conversation history into prompt |
| `StrOutputParser` | Extract plain string from AIMessage |
| `HumanMessage / AIMessage` | Typed chat message objects |
| LCEL `\|` pipe | Chain prompt → LLM → parser |
| `.stream()` | Word-by-word streaming output |
| Windowed memory | Limit tokens with `history[-N:]` |
| Persistent history | Save/load chat from JSON file |
| Dynamic personas | Switch system prompt at runtime |

---

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Requires [Ollama](https://ollama.com) running locally with `gemma3` pulled:

```bash
ollama pull gemma3
ollama serve
```

---

## Project Structure

```
.
├── main.py               # PR summarizer entry point
├── chatbot.py            # Chatbot entry point
├── requirements.txt
├── chains/
│   ├── __init__.py
│   └── review_chains.py  # All 4 PR review chains
├── samples/
│   └── sample_pr.diff    # Sample diff for testing
└── mds/
    ├── pr_summeriser.md      # PR summarizer guide
    └── langchain_learnings.md # Personal learning notes
```

---

## What's Next

- **RAG** — chat with your own documents using embeddings + vector store
- **Agents** — LLM decides which tools to use dynamically
- **LangGraph** — multi-step workflows with loops and branches
