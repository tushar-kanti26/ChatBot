from fastapi import FastAPI

from app.routes.chatbot import router as chatbot_router
from fastapi.middleware.cors import CORSMiddleware

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.head("/")
def hello():
    return {"message":"Welcome to Edusync AI service!"}

app.include_router(chatbot_router, prefix="/chatbot", tags=["Chatbot"])