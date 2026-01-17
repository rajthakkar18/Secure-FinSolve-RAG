import os
from langchain_community.document_loaders import DirectoryLoader, TextLoader, CSVLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Setup paths correctly
current_dir = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(current_dir, "resources", "data")
CHROMA_PATH = os.path.join(current_dir, "chroma_db")

print(f"Checking for data at: {DATA_PATH}")

# 2. Embedding Model (Memory)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def load_and_tag_data():
    all_docs = []
    
    if not os.path.exists(DATA_PATH):
        print(f"Error: Folder not found at {DATA_PATH}")
        return

    # Loop through each department folder
    for department in os.listdir(DATA_PATH):
        dept_path = os.path.join(DATA_PATH, department)
        
        if os.path.isdir(dept_path):
            print(f"📂 Processing department: {department.upper()}")
            
            # LOAD MARKDOWN FILES (Forcing UTF-8 to fix your error)
            md_loader = DirectoryLoader(
                dept_path, 
                glob="**/*.md", 
                loader_cls=TextLoader, 
                loader_kwargs={'encoding': 'utf-8'}
            )
            
            # LOAD CSV FILES (Specifically for hr_data.csv)
            csv_loader = DirectoryLoader(
                dept_path, 
                glob="**/*.csv", 
                loader_cls=CSVLoader, 
                loader_kwargs={'encoding': 'utf-8'}
            )
            
            # Combine them
            docs = md_loader.load() + csv_loader.load()
            
            # Tag each document with the department name
            for doc in docs:
                doc.metadata["role"] = department.lower()
                all_docs.append(doc)

    # 3. Split the text into smaller chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(all_docs)
    
    # 4. Save to ChromaDB
    print(f"💾 Saving {len(chunks)} chunks to {CHROMA_PATH}...")
    db = Chroma.from_documents(
        chunks, embeddings, persist_directory=CHROMA_PATH
    )
    print("✅ Done! Your data is now indexed and secured by role.")

if __name__ == "__main__":
    load_and_tag_data()