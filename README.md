# YouTube-to-Blog AI Agent (LangGraph & Gemini)

An intelligent, state-driven AI agent that takes a YouTube video URL, extracts its transcript, and uses Google's Gemini 2.5 Flash model to generate an SEO-optimized title and a comprehensive, scannable Markdown blog post. 

Built using **LangGraph** for structured state orchestration and **LangChain** for LLM interaction.

## Features

- **State-Driven Workflow:** Uses LangGraph's sequential routing to ensure stable data flow between tasks.
- **Robust Transcript Extraction:** Seamlessly pulls video transcripts natively via the YouTube Transcript API.
- **Rate-Limit Insulation:** Implements strategic execution pauses (`time.sleep`) between LLM calls to safely respect Free Tier API quotas.
- **Self-Healing State Architecture:** Captures execution errors at any node and propagates graceful fallbacks without crashing the program.
- **Scannable Markdown Output:** Generates long-form technical blog posts complete with headers, bullet points, and code block formatting.

## Architecture Pipeline

The agent is organized into three distinct execution checkpoints (Nodes):

1. **Transcript Node:** Extracts the 11-character Video ID using regular expressions and fetches the text transcript.
2. **Title Generator Node:** Pauses for safety, then processes the first 6,000 characters of the transcript to generate an SEO-friendly headline.
3. **Blog Content Node:** Pauses for safety, reads both the finalized title and transcript data, and expands them into a full blog post.

## Prerequisites

Ensure you have the following installed on your machine:
- Python 3.10 or higher
- [uv](https://github.com/astral-sh/uv) (Recommended fast Python package manager)

