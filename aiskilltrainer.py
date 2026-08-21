# imports
import streamlit as st
import os
from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
import chromadb
from prompt import get_system_prompt
from chunking import chunk_text

# env + pre-set models

load_dotenv(override=True)

api_key = os.getenv("OPENAI_API_KEY")
openai_client = OpenAI(api_key=api_key)

PDF_PATH = "rag_knowledge_base_200_skills.pdf"
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-5.6-luna"

# create database

chroma_client = chromadb.PersistentClient(
    path="./aiskillbuilder_v2"
)

collection = chroma_client.get_or_create_collection(
    name="aiskillbuilder_v2"
)

# helper functions (creating embeddings, loading pdfs)


def create_embedding(text):
    response = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )

    return response.data[0].embedding


def load_pdf_and_chunk():
    reader = PdfReader(PDF_PATH)

    chunks_with_citations = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text:
            page_chunks = chunk_text(text)

            for chunk in page_chunks:
                chunks_with_citations.append(
                    {
                        "text": chunk,
                        "page": page_number
                    }
                )

    return chunks_with_citations


def retrieve_context(question, number_of_results):
    question_embedding = create_embedding(question)

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=number_of_results,
        include=["documents", "metadatas"]
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    retrieved = []

    for document, metadata in zip(documents, metadatas):
        retrieved.append(
            {
                "text": document,
                "page": metadata["page"]
            }
        )

    return retrieved


# start of main code


chunks = load_pdf_and_chunk()


if "messages" not in st.session_state:
    st.session_state.messages = []


with st.sidebar:
    # sidebar
    st.title("Skillearn")

    selected_page = st.radio(
        "Choose a page",
        [
            "Chat",
            "Handbook Information",
            "Settings"
        ]
    )

    st.divider()

    number_of_results = st.slider(
        "Context chunks",
        min_value=1,
        max_value=8,
        value=4
    )

    st.divider()

    st.write(f"PDF chunks: {len(chunks)}")
    st.write(f"Stored chunks: {collection.count()}")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# chat interface
if selected_page == "Chat":
    st.title("Skillearn")

    st.caption(
        f"{len(chunks)} chunks loaded from the skills handbook."
    )

    if st.button("Create embeddings and store in Chroma"):
        progress_bar = st.progress(0)
        status_text = st.empty()

        total_chunks = len(chunks)

        for i, chunk_data in enumerate(chunks):
            chunk = chunk_data["text"]
            page_number = chunk_data["page"]

            status_text.text(
                f"Embedding chunk {i + 1} of {total_chunks}..."
            )

            # grab chunk and page number then create embedding

            embedding = create_embedding(chunk)

            # update or insert the embedding and page number to chromadb

            collection.upsert(
                ids=[f"chunk_{i}"],
                documents=[chunk],
                embeddings=[embedding],
                metadatas=[
                    {
                        "chunk_number": i,
                        "page": page_number,
                        "source": PDF_PATH
                    }
                ]
            )

            # update progress bar

            progress_bar.progress(
                (i + 1) / total_chunks
            )

        status_text.text("Embedding complete!")

        st.success(
            f"Stored {total_chunks} chunks in Chroma."
        )

    # retrieve previous session state if required

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if "sources" in message:
                st.caption(message["sources"])

    # audio input

    audio = st.audio_input("🎤 Speak", key="voice_input")

    typed_question = st.chat_input(
        "Ask something you want to learn..."
    )

    question = None

    if typed_question:
        question = typed_question

    elif audio:
        audio_bytes = audio.getvalue()
        audio_id = hash(audio_bytes)

        if st.session_state.get("last_audio_id") != audio_id:
            st.session_state.last_audio_id = audio_id

            transcript = openai_client.audio.transcriptions.create(
                model="whisper-1",
                file=audio
            )

            question = transcript.text

    if question:
        with st.chat_message("user"):
            st.markdown(question)

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        if collection.count() == 0:
            with st.chat_message("assistant"):
                warning_message = (
                    "Create the embeddings first using the button above."
                )

                st.warning(warning_message)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": warning_message
                }
            )

        else:
            retrieved_chunks = retrieve_context(
                question,
                number_of_results
            )

            retrieved_text = "\n\n---\n\n".join(
                [
                    f"[Skills Handbook, Page {chunk['page']}]\n"
                    f"{chunk['text']}"
                    for chunk in retrieved_chunks
                ]
            )

            system_prompt = get_system_prompt(
                retrieved_text
            )

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = openai_client.responses.create(
                        model=CHAT_MODEL,
                        instructions=system_prompt,
                        input=question
                    )

                    answer = response.output_text

                    pages = sorted(
                        set(
                            chunk["page"]
                            for chunk in retrieved_chunks
                        )
                    )

                    sources = ", ".join(
                        f"Page {page_number}"
                        for page_number in pages
                    )

                    source_caption = (
                        f"📚 Sources: Skills Handbook — {sources}"
                    )

                    st.markdown(answer)
                    st.caption(source_caption)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": source_caption
                }
            )


# handbook information page

elif selected_page == "Handbook Information":
    st.title("Handbook Information")

    st.write(
        "This application answers questions using information "
        "from the skills handbook."
    )

    st.write(f"PDF file: {PDF_PATH}")
    st.write(f"Number of PDF chunks: {len(chunks)}")
    st.write(f"Chunks stored in Chroma: {collection.count()}")
    st.write(f"Embedding model: {EMBEDDING_MODEL}")
    st.write(f"Chat model: {CHAT_MODEL}")

# settings page

elif selected_page == "Settings":
    st.title("Settings")

    st.subheader("Chat history")

    if st.button("Delete chat history"):
        st.session_state.messages = []
        st.success("Chat history deleted.")

    st.subheader("Current models")

    st.write(f"Embedding model: {EMBEDDING_MODEL}")
    st.write(f"OpenAI model: {CHAT_MODEL}")

    st.subheader("Retrieval")

    st.write(
        f"The app currently retrieves {number_of_results} "
        "chunks for each question."
    )