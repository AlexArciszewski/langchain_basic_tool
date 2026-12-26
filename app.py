
from pathlib import Path

import streamlit as st

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain_core.runnables import Runnable, RunnablePassthrough
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import TokenTextSplitter


# Configuration
PDF_PATH = Path("Intro+to+AI+-+Course+notes.pdf")
CHROMA_PERSIST_DIRECTORY = "./chroma_db"

EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen2.5:7b"

CHUNK_SIZE = 200
CHUNK_OVERLAP = 40

RETRIEVER_K = 1
RETRIEVER_LAMBDA_MULT = 0.7


# Prompts
PROMPT_RETRIEVING_S = """
You will receive a question from a student taking the Intro to AI course.
Answer the question using only the provided context.
If the answer is not present in the context, say that you cannot find
the answer in the provided course materials.
"""

PROMPT_TEMPLATE_RETRIEVING_H = """
This is the question:
{question}

This is the context:
{context}
"""


def load_and_split_pdf(pdf_path: Path) -> list[Document]:
    """Load a PDF document and split it into smaller text chunks."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    loader_pdf = PyPDFLoader(str(pdf_path))
    docs_list = loader_pdf.load()

    token_splitter = TokenTextSplitter(
        encoding_name="cl100k_base",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    docs_list_tokens_split = token_splitter.split_documents(docs_list)

    return docs_list_tokens_split


def create_retriever(
    documents: list[Document],
) -> VectorStoreRetriever:
    """Create a Chroma vector store and return its retriever."""
    embedding = OllamaEmbeddings(model=EMBEDDING_MODEL)

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embedding,
        persist_directory=CHROMA_PERSIST_DIRECTORY,
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": RETRIEVER_K,
            "lambda_mult": RETRIEVER_LAMBDA_MULT,
        },
    )

    return retriever


def build_rag_chain() -> Runnable:
    """Build the RAG chain using a local Ollama model."""
    documents = load_and_split_pdf(PDF_PATH)
    retriever = create_retriever(documents)

    prompt_retrieving_s = SystemMessage(
        content=PROMPT_RETRIEVING_S
    )

    prompt_template_retrieving_h = (
        HumanMessagePromptTemplate.from_template(
            PROMPT_TEMPLATE_RETRIEVING_H
        )
    )

    chat_prompt_template_retrieving = ChatPromptTemplate(
        [
            prompt_retrieving_s,
            prompt_template_retrieving_h,
        ]
    )

    chat = ChatOllama(
        model=LLM_MODEL,
        temperature=0,
    )

    str_output_parser = StrOutputParser()

    chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough(),
        }
        | chat_prompt_template_retrieving
        | chat
        | str_output_parser
    )

    return chain


@st.cache_resource
def get_rag_chain() -> Runnable:
    """Initialize and cache the RAG chain."""
    return build_rag_chain()



def main() -> None:
    """Run the Streamlit application."""
    st.title("AI Course Assistant")

    st.write(
        "Ask questions about the Intro to AI course materials."
    )

    st.header("Ask a question", divider="blue")

    question = st.text_input("Type your question:")

    if st.button("Ask"):
        if question.strip():
            try:
                rag_chain = get_rag_chain()

                st.write("### Answer")

                st.write_stream(rag_chain.stream(question))

            except Exception as error:
                st.error(
                    f"Could not generate an answer: {error}"
                )
        else:
            st.warning("Please type your question.")


if __name__ == "__main__":
    main()
