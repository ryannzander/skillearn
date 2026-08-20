# Skillearn

Skillearn is a Streamlit AI learning assistant that uses RAG to answer questions from the skills handbook PDF.

## Features

* PDF text extraction
* OpenAI embeddings
* ChromaDB vector search
* Ollama Llama 3.2 responses
* Voice input with Whisper
* Streamlit chat interface

## Packages

pip install streamlit openai python-dotenv pypdf chromadb ollama streamlit-mic-recorder

## Setup

Create a `.env` file:

OPENAI_API_KEY=your_key_here


Make sure Ollama is installed, then run:

ollama pull llama3.2
streamlit run aiskilltrainer.py


## Files

aiskilltrainer.py
chunking.py
prompt.py
200_Skills_Compact_50_Page_Handbook.pdf
.env

