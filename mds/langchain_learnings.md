# LangChain Learnings

## Core Concept — The Chain

Every LangChain chain follows this pattern:

```
prompt | llm | parser
```

- `prompt` — formats your input into a message for the LLM
- `llm` — sends it to the model, gets a response back
- `parser` — converts the response to a usable format (plain string)

The `|` pipe passes output of one step as input to the next. Same idea as Unix pipes.

---

## Project 1 — PR Summarizer (`main.py`)

### What it does
Takes a Git PR diff file and runs it through 4 AI chains, each with a different expert persona.

### Files
```
main.py                   — entry point, runs the chains, prints output
chains/review_chains.py   — defines all 4 chains
samples/sample_pr.diff    — sample diff to test with
```

### Run
```bash
python3 main.py                    # uses sample diff
python3 main.py --diff my.diff     # your own diff
python3 main.py --model mistral    # switch model
```

### The 4 Chains

| Chain | Persona | Output |
|---|---|---|
| `summary_chain` | Senior engineer | What changed, in plain English |
| `testing_chain` | QA engineer | What to test before approving |
| `concerns_chain` | Security engineer | Red flags and bad practices |
| `archetech_chain` | Architect | Is anything existing breaking |

### Key code pattern
```python
# Define prompt with a variable slot
summary_prompt = ChatPromptTemplate.from_template("""
You are a senior engineer. Analyze this diff:
{diff}
""")

# Build the chain
def summary_chain(llm):
    return summary_prompt | llm | StrOutputParser()

# Invoke it
result = summary_chain(llm).invoke({"diff": diff_text})
```

### LangChain concepts used
- `ChatOllama` — connects to local Ollama model
- `ChatPromptTemplate.from_template()` — prompt with `{variable}` slots
- `StrOutputParser` — extracts plain string from AIMessage
- LCEL `|` pipe — chains steps together

---

## Project 2 — Chatbot (`chatbot.py`)

### What it does
A terminal chatbot with streaming output, conversation memory, persistent history, and switchable personas.

### Run
```bash
python3 chatbot.py                        # default assistant persona
python3 chatbot.py --persona tutor        # patient coding teacher
python3 chatbot.py --persona reviewer     # strict code reviewer
python3 chatbot.py --persona sarcastic    # dry humor
python3 chatbot.py --fresh                # ignore saved history, start clean
```

### Features built

#### 1. Memory (runtime)
Stores conversation as a Python list. Passed into the prompt each turn so LLM sees context.
```python
history = []  # plain list, lives in RAM only

history.append(HumanMessage(content=question))
history.append(AIMessage(content=response))
```

#### 2. Windowed memory (token control)
Only last 6 messages sent to LLM — prevents token count growing forever.
```python
MAX_HISTORY = 6
"history": history[-MAX_HISTORY:]  # slice — only last 6
```

#### 3. Streaming
Prints words as LLM generates them instead of waiting for full response.
```python
# .invoke() — waits, dumps all at once
# .stream() — yields chunks as they arrive
for chunk in chain.stream({"history": ..., "question": ...}):
    print(chunk, end="")
```

#### 4. Persistent history
Saves conversation to `chat_history.json` after every message. Reloaded on next run.
```python
# Save
json.dumps([{"type": "human", "content": "..."}, ...])

# Load
HumanMessage(content=item["content"])  # reconstruct from JSON
AIMessage(content=item["content"])
```

#### 5. Personas
System prompt changes based on `--persona` flag. Same chain, different instructions.
```python
PERSONAS = {
    "assistant": "You are a helpful assistant...",
    "tutor":     "You are a patient coding tutor...",
    "reviewer":  "You are a strict code reviewer...",
    "sarcastic": "You are a sarcastic but helpful assistant...",
}
```

### Key code pattern — prompt with history
```python
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),               # persona instructions
    MessagesPlaceholder(variable_name="history"),  # past messages injected here
    ("human", "{question}"),                 # current user message
])
```

### LangChain concepts used
- `MessagesPlaceholder` — slot in prompt where message list gets injected
- `HumanMessage / AIMessage` — typed message objects LangChain uses internally
- `.stream()` — generator that yields chunks as LLM produces them
- Dynamic chain factory — `make_chain(persona)` builds a new chain at runtime

---

## Concepts Comparison

| | PR Summarizer | Chatbot |
|---|---|---|
| Memory | None | Runtime list + JSON file |
| Output | All at once | Streaming word by word |
| Prompt | Single template | System + history + question |
| Turns | 1 (batch) | Unlimited (loop) |
| Personas | Fixed (hardcoded) | Switchable via --persona flag |

---

## MCP vs LangChain

| | LangChain | MCP |
|---|---|---|
| What it is | Python framework for building AI apps | Communication protocol |
| You write | Application code (chains, agents) | Tool servers |
| Analogy | React (build UIs) | HTTP (how browsers talk to servers) |
| Used for | Defining how your app works | How AI accesses external tools |

They are not competing — LangChain builds the app logic, MCP servers give it access to tools.

---

## What's Next

1. **RAG** — chat with your own documents (PDF, text file)
   - New concepts: document loaders, embeddings, vector stores
   - Build: ask questions about any document

2. **Agents** — LLM decides which tools to use and in what order
   - New concepts: `AgentExecutor`, tools
   - Build: agent that can search + calculate + read files

3. **LangGraph** — multi-step workflows with loops and branches
   - Build: if concerns found, loop back and ask LLM to suggest fixes
