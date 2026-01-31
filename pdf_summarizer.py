#!/usr/bin/env python3
"""Simple PDF Summarizer using AWS Bedrock."""

import click
import fitz  # pymupdf
from pathlib import Path
from rich.console import Console
from rich.panel import Panel

console = Console()


"""
PDF Book Summarizer using AWS Bedrock
=====================================

A command-line tool to summarize PDF book chapters using Claude models on AWS Bedrock.

Installation
------------
    pip install langchain langchain-aws pymupdf click rich

AWS Setup
---------
    1. Configure AWS credentials:
        $ aws configure --profile default

    2. Enable Claude models in AWS Bedrock Console:
        - Go to AWS Console → Amazon Bedrock → Model access
        - Enable "Anthropic Claude Sonnet 4" (or other models)

Usage
-----
    Get PDF info (page count):
        $ python pdf_summarizer.py info book.pdf

    Summarize pages:
        $ python pdf_summarizer.py summarize book.pdf -s 1 -e 20

Examples
--------
    Get PDF information:
        $ python pdf_summarizer.py info book.pdf
        $ python pdf_summarizer.py info /path/to/my_book.pdf
        $ python pdf_summarizer.py info "Book With Spaces.pdf"

    Basic summarization:
        $ python pdf_summarizer.py summarize book.pdf -s 1 -e 20

    With chapter title:
        $ python pdf_summarizer.py summarize book.pdf -s 1 -e 20 -t "Introduction"

    Save to file:
        $ python pdf_summarizer.py summarize book.pdf -s 1 -e 20 -o summary.md

    Use specific AWS profile:
        $ python pdf_summarizer.py summarize book.pdf -s 1 -e 20 -p work

    Use different model:
        $ python pdf_summarizer.py summarize book.pdf -s 1 -e 20 -m opus-4

    Use different region:
        $ python pdf_summarizer.py summarize book.pdf -s 1 -e 20 -r us-west-2

    Combine multiple options:
        $ python pdf_summarizer.py summarize book.pdf \\
            -s 21 -e 50 \\
            -t "Chapter 1: Getting Started" \\
            -o chapter1.md \\
            -m sonnet-4 \\
            -p default \\
            -r us-east-1

Typical Workflow
----------------
    1. First, check how many pages the book has:
        $ python pdf_summarizer.py info book.pdf
        # Output: Total Pages: 400

    2. Then summarize each chapter by page range:
        $ python pdf_summarizer.py summarize book.pdf -s 1 -e 20 -t "Intro" -o ch00.md
        $ python pdf_summarizer.py summarize book.pdf -s 21 -e 50 -t "Chapter 1" -o ch01.md
        $ python pdf_summarizer.py summarize book.pdf -s 51 -e 80 -t "Chapter 2" -o ch02.md

Summarizing Multiple Chapters
-----------------------------
    Using a bash loop:
        $ for chapter in "1-20:Intro" "21-50:Ch1" "51-80:Ch2"; do
            IFS=':' read -r pages title <<< "$chapter"
            IFS='-' read -r start end <<< "$pages"
            python pdf_summarizer.py summarize book.pdf -s $start -e $end -t "$title" -o "${title}.md"
        done

    Append to single file:
        $ python pdf_summarizer.py summarize book.pdf -s 1 -e 20 -t "Intro" >> full_summary.md
        $ python pdf_summarizer.py summarize book.pdf -s 21 -e 50 -t "Ch1" >> full_summary.md

Help Commands
-------------
    $ python pdf_summarizer.py --help
    $ python pdf_summarizer.py info --help
    $ python pdf_summarizer.py summarize --help

License
-------
    MIT License
"""

MODELS = {
    "opus-4.5": "global.anthropic.claude-opus-4-5-20251101-v1:0",
    "sonnet-4.5": "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
}


@click.group()
def cli():
    """PDF Summarizer - Summarize book chapters using AWS Bedrock."""
    pass


@cli.command()
@click.argument('pdf_file', type=click.Path(exists=True))
def info(pdf_file: str):
    """
    Get PDF information (page count, metadata).

    Example: python pdf_summarizer.py info book.pdf
    """
    doc = fitz.open(pdf_file)

    console.print(Panel.fit(
        f"[bold]PDF Information[/bold]\n\n"
        f"[cyan]File:[/cyan] {pdf_file}\n"
        f"[cyan]Total Pages:[/cyan] {len(doc)}\n"
        f"[cyan]Title:[/cyan] {doc.metadata.get('title', 'N/A')}\n"
        f"[cyan]Author:[/cyan] {doc.metadata.get('author', 'N/A')}",
        border_style="blue"
    ))

    doc.close()


@cli.command()
@click.argument('pdf_file', type=click.Path(exists=True))
@click.option('-s', '--start', type=int, required=True, help='Start page (1-indexed)')
@click.option('-e', '--end', type=int, required=True, help='End page (1-indexed)')
@click.option('-t', '--title', type=str, default=None, help='Chapter title (optional)')
@click.option('-o', '--output', type=click.Path(), default=None, help='Output file (default: stdout)')
@click.option(
    '-m', '--model',
    type=click.Choice(['opus-4.5', 'sonnet-4.5']),
    default='opus-4.5',
    help='Model to use (default: opus-4.5)'
)
@click.option('-r', '--region', type=str, default='us-east-1', help='AWS region')
@click.option('-p', '--profile', type=str, default='default', help='AWS profile name')
def summarize(
    pdf_file: str,
    start: int,
    end: int,
    title: str,
    output: str,
    model: str,
    region: str,
    profile: str
):
    """
    Summarize a page range from the PDF.

    \b
    Examples:
        python pdf_summarizer.py summarize book.pdf -s 1 -e 20
        python pdf_summarizer.py summarize book.pdf -s 1 -e 20 -t "Introduction"
        python pdf_summarizer.py summarize book.pdf -s 1 -e 20 -o summary.md
        python pdf_summarizer.py summarize book.pdf -s 1 -e 20 -p my-aws-profile
    """
    from langchain_aws import ChatBedrock
    from botocore.config import Config

    # Open PDF
    console.print(f"[cyan]Opening:[/cyan] {pdf_file}")
    doc = fitz.open(pdf_file)
    total_pages = len(doc)

    # Validate page range
    if start < 1 or end > total_pages or start > end:
        console.print(f"[red]Error:[/red] Invalid page range. PDF has {total_pages} pages.")
        doc.close()
        return

    console.print(f"[cyan]Extracting pages:[/cyan] {start} to {end} (of {total_pages})")

    # Extract text
    text = ""
    for page_num in range(start - 1, end):
        text += doc[page_num].get_text()

    doc.close()

    word_count = len(text.split())
    console.print(f"[cyan]Extracted:[/cyan] {word_count:,} words")

    # Truncate if too long
    # Claude models support very large contexts (200K-1M tokens depending on model/API)
    # 1 token ≈ 4 chars
    # Setting high limit - Bedrock will error if exceeded, which is more informative than silent truncation
    max_chars = 3200000  # ~800K tokens - attempt to use extended context
    if len(text) > max_chars:
        text = text[:max_chars]
        console.print(f"[yellow]Warning:[/yellow] Text truncated to {max_chars:,} chars (~{max_chars//4:,} tokens)")

    console.print(f"[cyan]Input size:[/cyan] ~{len(text)//4:,} tokens")

    # Initialize LLM with optimized parameters
    console.print(f"[cyan]Using model:[/cyan] {model}")
    console.print(f"[cyan]AWS profile:[/cyan] {profile}")

    # Configure longer timeout for large requests (default is 60s, which is too short)
    bedrock_config = Config(
        read_timeout=600,  # 10 minutes - Opus with large context can take a while
        connect_timeout=10,
        retries={"max_attempts": 2}
    )

    llm = ChatBedrock(
        model_id=MODELS[model],
        region_name=region,
        credentials_profile_name=profile,
        config=bedrock_config,
        model_kwargs={
            # "temperature": 0.2,      # Low for factual summarization
            "max_tokens": 64000,      # Longer summaries
            # "top_p": 0.9,            # Focused sampling
        }
    )

    # Create prompt
    chapter_title = title or f"Pages {start}-{end}"

    prompt = f"""You are an expert at creating detailed, comprehensive book summaries. Your goal is to capture ALL important information from this section - be thorough and exhaustive. Do NOT be brief or concise. Provide as much detail as possible.

## {chapter_title}

{text}

---

Create an extremely detailed and comprehensive summary. Be thorough - capture every important concept, argument, example, and detail. Length is encouraged.

### Executive Summary
Provide a detailed overview of this section (4-6 paragraphs minimum). Cover the main themes, the author's purpose, the progression of ideas, and how this section fits into the broader work.

### Main Arguments & Themes
For each major argument or theme in this section:
- State the argument/theme clearly
- Explain the reasoning and logic behind it
- Describe how the author develops and supports it
- Note any nuances or qualifications the author makes

### Key Concepts & Terminology
For each important concept or term introduced:
- Define it precisely as the author presents it
- Explain its significance in the context of the chapter
- Note how it relates to other concepts
- Include any examples the author uses to illustrate it

### Detailed Content Breakdown
Go through the section systematically and summarize each major part/subsection in detail. Capture:
- The specific points made
- The evidence or reasoning provided
- Any examples, anecdotes, or case studies
- Data, statistics, or research cited
- Comparisons or contrasts drawn

### Examples & Evidence
List and describe ALL specific examples, case studies, stories, data points, research findings, or evidence the author presents:
- What is the example/evidence?
- What point does it support?
- What details are provided?

### Notable Quotes & Passages
Include significant quotes or memorable passages that capture key ideas (with brief context for each).

### Connections & Implications
- How does this section connect to previous content?
- What foundations does it lay for later sections?
- What are the broader implications of the ideas presented?
- How do the ideas relate to real-world applications?

### Critical Analysis
- What are the strengths of the author's arguments?
- Are there any limitations, assumptions, or potential counterarguments?
- What questions does this section raise?

### Key Takeaways
Provide a comprehensive list of the most important lessons, insights, and actionable points from this section.

Remember: Be as detailed and thorough as possible. Capture nuance. Do not abbreviate or summarize too briefly. The goal is a comprehensive reference that captures the full richness of the original text.
"""

    # Get summary
    console.print("[cyan]Generating summary...[/cyan]")

    with console.status("[bold green]Thinking..."):
        response = llm.invoke(prompt)
        summary = response.content

    # Extract token usage from LangChain Bedrock response
    input_tokens = "N/A"
    output_tokens = "N/A"

    # Check usage_metadata (newer LangChain versions)
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        um = response.usage_metadata
        input_tokens = getattr(um, "input_tokens", None) or um.get("input_tokens") if isinstance(um, dict) else None
        output_tokens = getattr(um, "output_tokens", None) or um.get("output_tokens") if isinstance(um, dict) else None

    # Check response_metadata.usage (Bedrock format)
    if input_tokens is None or input_tokens == "N/A":
        rm = response.response_metadata
        usage = rm.get("usage", {})
        input_tokens = usage.get("input_tokens") or usage.get("prompt_tokens")
        output_tokens = usage.get("output_tokens") or usage.get("completion_tokens")

        # Also check top-level keys
        if not input_tokens:
            input_tokens = rm.get("inputTokenCount") or rm.get("input_tokens")
        if not output_tokens:
            output_tokens = rm.get("outputTokenCount") or rm.get("output_tokens")

    # Final fallback - estimate from text length
    if not input_tokens:
        input_tokens = len(text) // 4  # Rough estimate: 1 token ≈ 4 chars
    if not output_tokens:
        output_tokens = len(summary) // 4

    # Format token counts
    input_tokens_str = f"{input_tokens:,}" if isinstance(input_tokens, int) else str(input_tokens)
    output_tokens_str = f"{output_tokens:,}" if isinstance(output_tokens, int) else str(output_tokens)

    # Build stats section
    stats = f"""---

## Summary Statistics

| Metric | Value |
|--------|-------|
| **Source File** | `{Path(pdf_file).name}` |
| **Pages Summarized** | {start}-{end} ({end - start + 1} pages) |
| **Words in Source** | {word_count:,} |
| **Model** | {model} |
| **Input Tokens** | {input_tokens_str} |
| **Output Tokens** | {output_tokens_str} |
"""

    # Output
    result = f"# {chapter_title}\n\n*Pages {start}-{end}*\n\n{summary}\n\n{stats}"

    if output:
        with open(output, 'w') as f:
            f.write(result)
        console.print(f"[green]✓[/green] Saved to: {output}")
    else:
        console.print("\n" + "=" * 50 + "\n")
        console.print(result)

    console.print("\n[green]✓ Done![/green]")


if __name__ == "__main__":
    cli()
