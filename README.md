````markdown
# PDF Book Summarizer

A command-line tool to summarize PDF book chapters using Claude models on AWS Bedrock.

## Features

- Extract PDF metadata and page count
- Summarize specific page ranges
- Multiple Claude model options (Opus 4.5, Sonnet 4.5)
- Save summaries to file or stdout
- Rich terminal output

## Installation

```bash
pip install langchain langchain-aws pymupdf click rich
```
````

## AWS Setup

1. Configure AWS credentials:

   ```bash
   aws configure --profile default
   ```

2. Enable Claude models in [AWS Bedrock Console](https://console.aws.amazon.com/bedrock/):
   - Go to **Amazon Bedrock → Model access**
   - Enable desired Anthropic Claude models

## Usage

### Get PDF Info

```bash
python pdf_summarizer.py info book.pdf
```

### Summarize Pages

```bash
# Basic usage
python pdf_summarizer.py summarize book.pdf -s 1 -e 20

# With chapter title
python pdf_summarizer.py summarize book.pdf -s 1 -e 20 -t "Introduction"

# Save to file
python pdf_summarizer.py summarize book.pdf -s 1 -e 20 -o summary.md

# Use different model and AWS profile
python pdf_summarizer.py summarize book.pdf -s 1 -e 20 -m sonnet-4.5 -p work
```

/Users/yarhooma/Zotero/storage/9YCQK74J/Kleppmann and Riccomini - 2026 - Designing data-intensive applications the big ideas behind reliable, scalable, and maintainable sys.pdf

python pdf_summarizer.py summarize '/Users/yarhooma/Zotero/storage/9YCQK74J/Kleppmann and Riccomini - 2026 - Designing data-intensive applications the big ideas behind reliable, scalable, and maintainable sys.pdf' -s 1 -e 31
