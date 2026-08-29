#!/usr/bin/env python3
"""Simple PDF Summarizer using AWS Bedrock."""

from pathlib import Path
from typing import Optional

import click
import fitz  # pymupdf
from rich.console import Console
from rich.panel import Panel

console = Console()

MODELS = {
    "opus-4.8": "us.anthropic.claude-opus-4-8"
}


def _content_to_text(content) -> str:
    """Normalize a LangChain message content (str or list of blocks) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                # Text blocks look like {"type": "text", "text": "..."}; skip non-text.
                if block.get("type", "text") == "text" and "text" in block:
                    parts.append(block["text"])
        return "".join(parts)
    return str(content)


def _extract_token_usage(response):
    """Pull (input_tokens, output_tokens) out of a LangChain Bedrock response.

    Returns (None, None) when usage data is unavailable.
    """
    # usage_metadata (newer LangChain) — may be a dict or an object.
    um = getattr(response, "usage_metadata", None)
    if um:
        if isinstance(um, dict):
            input_tokens = um.get("input_tokens")
            output_tokens = um.get("output_tokens")
        else:
            input_tokens = getattr(um, "input_tokens", None)
            output_tokens = getattr(um, "output_tokens", None)
        if input_tokens or output_tokens:
            return input_tokens, output_tokens

    # response_metadata.usage (Bedrock format) and top-level fallbacks.
    rm = getattr(response, "response_metadata", None) or {}
    usage = rm.get("usage", {})
    input_tokens = (
        usage.get("input_tokens")
        or usage.get("prompt_tokens")
        or rm.get("inputTokenCount")
        or rm.get("input_tokens")
    )
    output_tokens = (
        usage.get("output_tokens")
        or usage.get("completion_tokens")
        or rm.get("outputTokenCount")
        or rm.get("output_tokens")
    )
    return input_tokens, output_tokens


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
    try:
        doc = fitz.open(pdf_file)
    except Exception as exc:
        console.print(f"[red]Error:[/red] Could not open PDF: {exc}")
        raise SystemExit(1)

    try:
        metadata = doc.metadata or {}
        console.print(Panel.fit(
            f"[bold]PDF Information[/bold]\n\n"
            f"[cyan]File:[/cyan] {pdf_file}\n"
            f"[cyan]Total Pages:[/cyan] {len(doc)}\n"
            f"[cyan]Title:[/cyan] {metadata.get('title') or 'N/A'}\n"
            f"[cyan]Author:[/cyan] {metadata.get('author') or 'N/A'}",
            border_style="blue"
        ))
    finally:
        doc.close()


@cli.command()
@click.argument('pdf_file', type=click.Path(exists=True))
@click.option('-s', '--start', type=int, required=True, help='Start page (1-indexed)')
@click.option('-e', '--end', type=int, required=True, help='End page (1-indexed)')
@click.option('-t', '--title', type=str, default=None, help='Chapter title (optional)')
@click.option('-o', '--output', type=click.Path(), default=None, help='Output file (default: stdout)')
@click.option(
    '-m', '--model',
    type=click.Choice(['opus-4.8', 'opus-4.5', 'sonnet-4.5']),
    default='opus-4.8',
    help='Model to use (default: opus-4.8)'
)
@click.option('-r', '--region', type=str, default='us-east-1', help='AWS region')
@click.option('-p', '--profile', type=str, default='default', help='AWS profile name')
def summarize(
    pdf_file: str,
    start: int,
    end: int,
    title: Optional[str],
    output: Optional[str],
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
    try:
        doc = fitz.open(pdf_file)
    except Exception as exc:
        console.print(f"[red]Error:[/red] Could not open PDF: {exc}")
        raise SystemExit(1)

    try:
        total_pages = len(doc)

        # Validate page range
        if start < 1 or end > total_pages or start > end:
            console.print(f"[red]Error:[/red] Invalid page range. PDF has {total_pages} pages.")
            raise SystemExit(1)

        console.print(f"[cyan]Extracting pages:[/cyan] {start} to {end} (of {total_pages})")

        # Extract text with page markers so the model can anchor references
        parts = []
        for page_num in range(start - 1, end):
            parts.append(f"\n\n[Page {page_num + 1}]\n{doc[page_num].get_text()}")
        text = "".join(parts)
    finally:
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
            # Note: temperature is deprecated for Opus 4.8+; omit it.
            "max_tokens": 64000,  # Allow long summaries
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

    try:
        with console.status("[bold green]Thinking..."):
            response = llm.invoke(prompt)
    except Exception as exc:
        console.print(f"[red]Error:[/red] Bedrock request failed: {exc}")
        console.print(
            "[yellow]Hint:[/yellow] Check that your AWS credentials are valid and that "
            "the selected model is enabled in the Bedrock console for this region."
        )
        raise SystemExit(1)

    # response.content can be a string or a list of content blocks depending on
    # the langchain-aws version / whether extra blocks are present. Normalize it.
    summary = _content_to_text(response.content)

    input_tokens, output_tokens = _extract_token_usage(response)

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
        with open(output, 'w', encoding='utf-8') as f:
            f.write(result)
        console.print(f"[green]✓[/green] Saved to: {output}")
    else:
        console.print("\n" + "=" * 50 + "\n")
        console.print(result)

    console.print("\n[green]✓ Done![/green]")


if __name__ == "__main__":
    cli()
