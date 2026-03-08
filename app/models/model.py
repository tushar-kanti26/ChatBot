import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.embeddings import Embeddings  

load_dotenv()


gemini_1 = os.getenv("GEMINI_1")


##<<----------------------------------------LLM MODELS-------------------------------------------------##

def chat_model(temperature=0.3):
    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        temperature=temperature,
        google_api_key=gemini_1,
    )
    return model
   


##<<--------------------------------EMBEDDING MODEL------------------------------------------->>

def get_embedding_model():
    """ functions for embeddings models"""
    embedding = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001", 
    google_api_key=gemini_1,
    output_dimensionality=384)
    return embedding