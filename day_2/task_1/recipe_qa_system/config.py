from dotenv import load_dotenv
import os

load_dotenv()

class Config:
    ZAI_API_KEY = os.getenv("ZAI_API_KEY")
    CHROMA_COLLECTION = "recipe_vectors"