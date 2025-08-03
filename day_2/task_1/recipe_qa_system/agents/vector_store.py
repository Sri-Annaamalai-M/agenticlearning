from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from config import Config

class VectorStore:
    def __init__(self):
        self.embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.vector_store = Chroma(
            collection_name=Config.CHROMA_COLLECTION,
            embedding_function=self.embedding_function,
            persist_directory="./chroma_db"
        )

    def add_documents(self, documents, batch_size=1000):
        """
        Add documents to the vector store in batches to handle large datasets
        """
        total_docs = len(documents)
        print(f"Adding {total_docs} documents in batches of {batch_size}")
        
        for i in range(0, total_docs, batch_size):
            batch = documents[i:i + batch_size]
            batch_num = (i // batch_size) + 1
            total_batches = (total_docs + batch_size - 1) // batch_size
            
            print(f"Processing batch {batch_num}/{total_batches} ({len(batch)} documents)")
            try:
                self.vector_store.add_documents(batch)
                print(f"✓ Successfully added batch {batch_num}")
            except Exception as e:
                print(f"✗ Error adding batch {batch_num}: {str(e)}")
                raise
        
        # Persist after all batches are added
        self.vector_store.persist()
        print(f"✓ All {total_docs} documents added to vector store")

    def get_retriever(self):
        return self.vector_store.as_retriever(
            search_kwargs={
                "k": 8  
            }
        )
    
    def get_diverse_retriever(self):
        """Get a retriever optimized for general cooking questions"""
        return self.vector_store.as_retriever(
            search_kwargs={
                "k": 12  # More documents for general questions
            }
        )