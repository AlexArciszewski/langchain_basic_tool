from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import TokenTextSplitter

from langchain_core.output_parsers.string import StrOutputParser
from langchain_core.messages import SystemMessage
from langchain_core.prompts import (
    PromptTemplate,
    HumanMessagePromptTemplate,
    ChatPromptTemplate,
)
from langchain_core.runnables import RunnablePassthrough

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma


load_dotenv()

print("LangChain imports successful!")

loader_pdf = PyPDFLoader("Intro+to+AI+-+Course+notes.pdf")
docs_list = loader_pdf.load()
print(docs_list)


token_splitter = TokenTextSplitter(
    encoding_name="cl100k_base",
    chunk_size=200,
    chunk_overlap=40
)

docs_list_tokens_split = token_splitter.split_documents(docs_list)

#Embedding

embedding = OpenAIEmbeddings(model='text-embedding-3-small')

vectorstore = Chroma.from_documents(
    documents = docs_list_tokens_split,
    embedding = embedding,
    persist_directory = "./chroma_db"
)


