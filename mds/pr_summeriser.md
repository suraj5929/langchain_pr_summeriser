# LangChain PR Review Summarizer
> Local setup guide — Ollama + LangChain, zero API cost

---

## What You're Building

A CLI tool that takes any Git PR diff and produces:
- **Summary** — what changed, in plain English
- **Test checklist** — specific scenarios to verify
- **Concerns** — security issues, bad practices, red flags

**LangChain concepts covered:** `ChatOllama`, `ChatPromptTemplate`, `StrOutputParser`, LCEL pipe (`|`)

---

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running

---

## Step 1 — Install Ollama & Pull a Model

```bash
# Install Ollama (Linux)
curl -fsSL https://ollama.com/install.sh | sh

# Start Ollama (if not running as daemon)
ollama serve

# Pull a model — pick one:
ollama pull llama3.1       # recommended, 8B, good reasoning
ollama pull qwen2.5        # best for tool/agent use cases
ollama pull mistral        # lightest, fastest

# Verify it works
curl http://localhost:11434/api/generate -d '{
  "model": "llama3.1",
  "prompt": "say hello",
  "stream": false
}'
```

---

## Step 2 — Project Setup

```bash
mkdir pr-reviewer && cd pr-reviewer
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

pip install langchain-ollama langchain-core langchain rich
```

### Folder structure to create:

```
pr-reviewer/
├── main.py
├── requirements.txt
├── chains/
│   ├── __init__.py
│   └── review_chains.py
└── samples/
    └── sample_pr.diff
```

```bash
mkdir chains samples
touch chains/__init__.py
```

---

## Step 3 — Create the Chains (`chains/review_chains.py`)

This file has 3 LangChain chains. Each chain = `prompt | llm | parser`.

```python
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

def get_llm(model: str = "llama3.1", temperature: float = 0):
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
```

---

## Step 4 — Create the Entry Point (`main.py`)

```python
#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.progress import Progress, SpinnerColumn, TextColumn

from chains.review_chains import get_llm, summary_chain, testing_chain, concerns_chain

console = Console()

def print_section(title, content, color="cyan"):
    console.print(Panel(
        Markdown(content),
        title=f"[bold {color}]{title}[/bold {color}]",
        border_style=color,
        padding=(1, 2)
    ))

def run_with_spinner(label, fn):
    with Progress(
        SpinnerColumn(),
        TextColumn(f"[cyan]{label}...[/cyan]"),
        transient=True,
        console=console
    ) as progress:
        progress.add_task("", total=None)
        return fn()

def review_pr(diff, model="llama3.1"):
    llm = get_llm(model=model)
    console.print(f"\n[bold]PR Review Summarizer[/bold] — model: [green]{model}[/green]\n")

    summary = run_with_spinner(
        "Summarizing changes",
        lambda: summary_chain(llm).invoke({"diff": diff})
    )
    print_section("📋 What Changed", summary, "cyan")

    tests = run_with_spinner(
        "Generating test checklist",
        lambda: testing_chain(llm).invoke({"diff": diff})
    )
    print_section("✅ What to Test", tests, "green")

    concerns = run_with_spinner(
        "Checking for concerns",
        lambda: concerns_chain(llm).invoke({"diff": diff})
    )
    print_section("⚠️  Concerns & Red Flags", concerns, "yellow")

    console.print("\n[bold green]✓ Review complete![/bold green]\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diff", type=str, default=None)
    parser.add_argument("--model", type=str, default="llama3.1")
    args = parser.parse_args()

    if args.diff:
        diff = Path(args.diff).read_text()
    else:
        sample = Path("samples/sample_pr.diff")
        if not sample.exists():
            print("No diff provided and sample not found.")
            sys.exit(1)
        diff = sample.read_text()
        console.print("[dim]Using sample diff[/dim]")

    review_pr(diff=diff, model=args.model)

if __name__ == "__main__":
    main()
```

---

## Step 5 — Create a Sample Diff (`samples/sample_pr.diff`)

```diff
diff --git a/auth/login.py b/auth/login.py
index a3f1c2d..b7e9f1a 100644
--- a/auth/login.py
+++ b/auth/login.py
@@ -1,20 +1,35 @@
 import hashlib
+import bcrypt
+import jwt
+from datetime import datetime, timedelta
 from db import get_user

-def login(username, password):
-    user = get_user(username)
-    hashed = hashlib.md5(password.encode()).hexdigest()
-    if user and user['password'] == hashed:
-        return {"status": "ok", "user": username}
-    return {"status": "fail"}
+SECRET_KEY = "super-secret-key"
+TOKEN_EXPIRY_HOURS = 24
+
+def login(username, password):
+    user = get_user(username)
+    if not user:
+        return {"status": "fail", "reason": "user not found"}
+
+    if bcrypt.checkpw(password.encode(), user['password'].encode()):
+        token = _generate_token(username)
+        return {"status": "ok", "token": token}
+
+    return {"status": "fail", "reason": "invalid password"}
+
+def _generate_token(username):
+    payload = {
+        "sub": username,
+        "exp": datetime.utcnow() + timedelta(hours=TOKEN_EXPIRY_HOURS),
+        "iat": datetime.utcnow()
+    }
+    return jwt.encode(payload, SECRET_KEY, algorithm="HS256")
```

---

## Step 6 — Run It

```bash
# With sample diff
python main.py

# With your own diff
git diff main..your-branch > my.diff
python main.py --diff my.diff

# Switch model
python main.py --model qwen2.5
```

### Expected output:

```
PR Review Summarizer — model: llama3.1

╭─ 📋 What Changed ──────────────────────────────────╮
│  Replaces insecure MD5 password hashing with        │
│  bcrypt and introduces JWT token-based auth.        │
╰─────────────────────────────────────────────────────╯

╭─ ✅ What to Test ───────────────────────────────────╮
│  1. Valid login returns a JWT token                 │
│  2. Wrong password returns fail with reason         │
│  3. Unknown user returns "user not found"           │
│  4. Token expires after 24 hours                    │
╰─────────────────────────────────────────────────────╯

╭─ ⚠️  Concerns & Red Flags ─────────────────────────╮
│  • SECRET_KEY is hardcoded — move to env variable   │
│  • No token revocation / blacklist mechanism        │
│  • datetime.utcnow() is deprecated in Python 3.12   │
╰─────────────────────────────────────────────────────╯

✓ Review complete!
```

---

## LangChain Concepts Used

| Concept | What it does | Where |
|---|---|---|
| `ChatOllama` | Connects to local Ollama model | `get_llm()` |
| `ChatPromptTemplate` | Defines the prompt with variables | Each chain |
| `StrOutputParser` | Converts LLM response → plain string | Each chain |
| LCEL `\|` pipe | Chains prompt → LLM → parser | `return prompt \| llm \| parser` |

### LCEL Pattern (core idea):

```
prompt_template
    | llm              ← sends prompt, gets AIMessage back
    | StrOutputParser  ← converts AIMessage to string
```

This is the foundation of everything in LangChain.

---

## requirements.txt

```
langchain-ollama>=0.2.0
langchain-core>=0.3.0
langchain>=0.3.0
rich>=13.0.0
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Connection refused` | Run `ollama serve` in a separate terminal |
| `Model not found` | Run `ollama pull llama3.1` |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| Slow response | Switch to `mistral` (lighter model) |
| Bad output format | Lower temperature: `ChatOllama(model=..., temperature=0)` |

---

## What to Build Next

Once this works, natural extensions:

1. **Add a 4th chain** — auto-generate a one-line PR title from the diff
2. **Batch mode** — review all `.diff` files in a folder
3. **LangGraph upgrade** — if concerns are found, loop back and ask LLM to suggest fixes
4. **GitHub webhook** — trigger on PR open, post review as a comment automatically