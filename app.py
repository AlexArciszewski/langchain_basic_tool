
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

from langchain_core.messages import SystemMessage
from langchain_core.prompts import (
    HumanMessagePromptTemplate,
    ChatPromptTemplate,
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

import streamlit as st

# Load PDF
print("Loading PDF...")

loader_pdf = PyPDFLoader("Intro+to+AI+-+Course+notes.pdf")
docs_list = loader_pdf.load()

print(f"Loaded {len(docs_list)} pages.")


# Split documents into chunks
token_splitter = TokenTextSplitter(
    encoding_name="cl100k_base",
    chunk_size=200,
    chunk_overlap=40,
)

docs_list_tokens_split = token_splitter.split_documents(docs_list)

print(f"Created {len(docs_list_tokens_split)} chunks.")


# Create embeddings
embedding = OllamaEmbeddings(
    model="nomic-embed-text",
)


# Create vector store
vectorstore = Chroma.from_documents(
    documents=docs_list_tokens_split,
    embedding=embedding,
    persist_directory="./chroma_db",
)


# Create retriever
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 1,
        "lambda_mult": 0.7,
    },
)


# Define prompts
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

prompt_retrieving_s = SystemMessage(
    content=PROMPT_RETRIEVING_S
)

prompt_template_retrieving_h = HumanMessagePromptTemplate.from_template(
    PROMPT_TEMPLATE_RETRIEVING_H
)

chat_prompt_template_retrieving = ChatPromptTemplate(
    [
        prompt_retrieving_s,
        prompt_template_retrieving_h,
    ]
)


# Initialize local LLM
chat = ChatOllama(
    model="qwen2.5:7b",
    temperature=0,
)


# Initialize output parser
str_output_parser = StrOutputParser()


# Create RAG chain
chain = (
    {
        "context": retriever,
        "question": RunnablePassthrough(),
    }
    | chat_prompt_template_retrieving
    | chat
    | str_output_parser
)


# Ask a question
question = "What did Alan Turing do?"

print("\nAnswer:")

for chunk in chain.stream(question):
    print(chunk, end="", flush=True)

print()

st.title("AI Course Assistant")

question = st.text_input("Ask a question about the course:")

if question:
    st.write("Answer:")

    response_placeholder = st.empty()
    answer = ""

    for chunk in chain.stream(question):
        answer += chunk
        response_placeholder.write(answer)