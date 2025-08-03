from data.preprocess import preprocess_data
from agents.vector_store import VectorStore
import os

def load_and_store_data(file_paths, file_types):
    if len(file_paths) != len(file_types):
        raise ValueError("Number of file paths must match number of file types.")

    # Initialize vector store
    print("Initializing Chroma vector store...")
    vector_store = VectorStore()

    total_documents = 0
    for file_path, file_type in zip(file_paths, file_types):
        try:
            # Check if file exists
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")
            print(f"Processing file: {file_path}")
            
            # Preprocess data
            documents = preprocess_data(file_path, file_type)
            total_documents += len(documents)
            print(f"Loaded {len(documents)} documents from {file_path}")

            # Store in Chroma
            try:
                vector_store.add_documents(documents)
                print(f"Added {len(documents)} documents to Chroma vector store")
            except Exception as e:
                print(f"Error adding documents to Chroma from {file_path}: {str(e)}")
                raise

        except Exception as e:
            print(f"Error processing file {file_path}: {str(e)}")
            raise

    print(f"Total documents processed: {total_documents}")
    return total_documents