import os

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


def create_vector_store(text):

    print("Step 1: Splitting text...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    chunks = splitter.split_text(text)

    print(f"Total Chunks: {len(chunks)}")

    print("Step 2: Loading Embedding Model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Step 3: Creating FAISS Index...")

    db = FAISS.from_texts(chunks, embeddings)

    os.makedirs("vectorstore", exist_ok=True)

    db.save_local("vectorstore")

    with open(os.path.join("vectorstore", "source_text.txt"), "w", encoding="utf-8") as handle:
        handle.write(text)

    print("Step 4: Vector Store Saved Successfully!")

    return db