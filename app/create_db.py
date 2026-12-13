from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pymupdf4llm import PyMuPDF4LLMLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

BASE_FOLDER = Path("app/base")


def create_db():
    docs = load_docs()
    chunks = chunkerize(docs)
    vetorize_chunks(chunks)


def load_docs():
    docs = []
    for pdf in BASE_FOLDER.glob("*.pdf"):
        loader = PyMuPDF4LLMLoader(str(pdf))
        docs.extend(loader.load())
    return docs


def chunkerize(documents):
    doc_separator = RecursiveCharacterTextSplitter(
        chunk_size=2000, chunk_overlap=500, length_function=len, add_start_index=True
    )
    return doc_separator.split_documents(documents)


def vetorize_chunks(chunks):
    Chroma.from_documents(
        chunks,
        GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001"),
        persist_directory="db",
    )


create_db()
