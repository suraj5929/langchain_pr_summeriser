#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.progress import Progress, SpinnerColumn, TextColumn

from chains.review_chains import get_llm, summary_chain, testing_chain, concerns_chain,archetech_chain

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


def review_pr(diff, model="gemma3"):
    llm = get_llm(model=model)
    console.print(f"\n[bold]PR Review Summarizer[/bold] — model: [green]{model}[/green]\n")

    summary = run_with_spinner(
        "Summarizing changes",
        lambda: summary_chain(llm).invoke({"diff": diff})
    )
    print_section("What Changed", summary, "cyan")

    tests = run_with_spinner(
        "Generating test checklist",
        lambda: testing_chain(llm).invoke({"diff": diff})
    )
    print_section("What to Test", tests, "green")

    concerns = run_with_spinner(
        "Checking for concerns",
        lambda: concerns_chain(llm).invoke({"diff": diff})
    )
    print_section("Concerns & Red Flags", concerns, "yellow")


    architect = run_with_spinner(
        "Architecture review",
        lambda: archetech_chain(llm).invoke({"diff": diff})
    )
    print_section("Architecture Review", architect, "magenta")
    console.print("\n[bold green]Review complete![/bold green]\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diff", type=str, default=None)
    parser.add_argument("--model", type=str, default="gemma3")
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
