from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_pinecone import PineconeVectorStore
from app.core.pinecone_client import index
from app.ChatBot.utils.memory import get_session_history
import tempfile 

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.embeddings import Embeddings  

load_dotenv()


gemini_1 = os.getenv("GEMINI_1")



llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    temperature=0.3,
    google_api_key=gemini_1,
)
   

parser=StrOutputParser()

embedding = GoogleGenerativeAIEmbeddings(
model="models/gemini-embedding-001", 
google_api_key=gemini_1,
output_dimensionality=384)


chat_prompt = ChatPromptTemplate([
    ("system", "You are a friendly academic assistant. Use the following context to answer:\n\n{context}. Don not return the answer with **symbols. Return plain text."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{user_message}")
])

chain = chat_prompt | llm | parser

runnable = RunnableWithMessageHistory(
    chain,
    get_session_history=get_session_history,
    input_messages_key="user_message",
    history_messages_key="history",
)


_retriever_cache: dict[str, object] = {}


def get_retriever(namespace: str, k: int = 3):
    """Cache retrievers per namespace to avoid recreating the Pinecone client on each request."""
    cache_key = f"{namespace}:{k}"
    if cache_key in _retriever_cache:
        return _retriever_cache[cache_key]

    vectorstore = PineconeVectorStore(
        index=index,
        embedding=embedding,
        namespace=namespace
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    _retriever_cache[cache_key] = retriever
    return retriever


def chat_with_namespace(user_message: str, namespace: str, session_id: str):
    retriever = get_retriever(namespace)
    docs = retriever.invoke(user_message)

    if not docs:
        # If no documents exist in the namespace, return a clear message rather than letting the LLM fall back.
        return "No documents found in the provided namespace. Please upload a file first."

    context = "\n\n".join([doc.page_content for doc in docs])

    response = runnable.invoke(
        {
            "user_message": user_message,
            "context": context
        },
        config={"configurable": {"session_id": session_id}}
    )

    return response