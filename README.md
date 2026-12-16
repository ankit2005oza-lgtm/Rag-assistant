# Agentic RAG Knowledge Assistant

![Screenshot](docs/screenshot.png)
Chat with PDF and text files, with sources.

**Flow:** extract text -> chunk -> embed -> cosine similarity search (in memory) -> the model checks the context and searches again if needed -> answer.

**Stack:** Python, Streamlit, pypdf, Gemini API

**Limits:** scanned PDFs are not supported; the index is rebuilt each session.

## Run
    pip install -r requirements.txt
    streamlit run app.py

## API key
Get a free key at https://aistudio.google.com/apikey and set it before running:

    export GEMINI_API_KEY="your-key"       # Mac/Linux
    $env:GEMINI_API_KEY="your-key"         # Windows PowerShell

On Streamlit Community Cloud add it under Secrets. Never commit the key.

## Tests
    pytest

## Retrieval check
    python evaluate.py

Measures Hit@1 on 8 questions about the sample document. It is a small sanity check, not a full benchmark.

## Local key file
Copy `.env.example` to `.env` and put your key in it. `.env` must never be uploaded.
