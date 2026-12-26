from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


print("LangChain imports successful!")

loader_pdf = PyPDFLoader("Intro+to+AI+-+Course+notes.pdf")
docs_list = loader_pdf.load()

print(f"Loaded {len(docs_list)} pages.")

token_splitter = TokenTextSplitter(
    encoding_name="cl100k_base",
    chunk_size=200,
    chunk_overlap=40
)

docs_list_tokens_split = token_splitter.split_documents(docs_list)

print(f"Created {len(docs_list_tokens_split)} chunks.")

embedding = OllamaEmbeddings(
    model="nomic-embed-text"
)

vectorstore = Chroma.from_documents(
    documents=docs_list_tokens_split,
    embedding=embedding,
    persist_directory="./chroma_db"
)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 1,
        "lambda_mult": 0.7
    }
)

results = retriever.invoke("What did Alan Turing do?")

print("\nSearch result:")
print(results[0].page_content)