import streamlit as st
import os
from dotenv import load_dotenv
from openai import OpenAI
import ollama
from pypdf import PdfReader
import chromadb
from prompt import get_system_prompt
from chunking import chunk_text

load_dotenv(override=True)

api_key = os.getenv("OPENAI_API_KEY")
openai_client = OpenAI(api_key=api_key)

PDF_PATH = "200_Skills_Compact_50_Page_Handbook.pdf"
EMBEDDING_MODEL = "text-embedding-3-small"
OLLAMA_MODEL = "llama3.2"

chroma_client = chromadb.PersistentClient(
    path="./aiskillbuilder_v2"
)

collection = chroma_client.get_or_create_collection(
    name="aiskillbuilder_v2"
)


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


def retrieve_context(question, n_results=4):

    question_embedding = create_embedding(question)

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=n_results,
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


chunks = load_pdf_and_chunk()


if "messages" not in st.session_state:
    st.session_state.messages = []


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
        page = chunk_data["page"]

        status_text.text(
            f"Embedding chunk {i + 1} of {total_chunks}..."
        )

        embedding = create_embedding(chunk)

        collection.upsert(
            ids=[f"chunk_{i}"],
            documents=[chunk],
            embeddings=[embedding],
            metadatas=[
                {
                    "chunk_number": i,
                    "page": page,
                    "source": PDF_PATH
                }
            ]
        )

        progress_bar.progress(
            (i + 1) / total_chunks
        )

    status_text.text("Embedding complete!")

    st.success(
        f"Stored {total_chunks} chunks in Chroma."
    )


for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


audio = st.audio_input("🎤 Speak")

typed_question = st.chat_input(
    "Ask something you want to learn..."
)

voice_question = None


if audio:

    transcript = openai_client.audio.transcriptions.create(
        model="whisper-1",
        file=audio
    )

    voice_question = transcript.text


question = voice_question or typed_question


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
            st.warning(
                "Create the embeddings first using the button above."
            )

    else:

        retrieved_chunks = retrieve_context(
            question,
            n_results=4
        )

        retrieved_text = "\n\n---\n\n".join(
            [
                f"[Skills Handbook, Page {chunk['page']}]\n{chunk['text']}"
                for chunk in retrieved_chunks
            ]
        )

        system_prompt = get_system_prompt(
            retrieved_text
        )

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                response = ollama.chat(
                    model=OLLAMA_MODEL,
                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": question
                        }
                    ]
                )

                answer = response["message"]["content"]

                pages = sorted(
                    set(chunk["page"] for chunk in retrieved_chunks)
                )

                sources = ", ".join(
                    f"Page {page}" for page in pages
                )

                st.caption(
                    f"📚 Sources: Skills Handbook — {sources}"
                )

                st.markdown(answer)


        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )