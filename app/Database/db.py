from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv
import os

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")

#engine of the databse 
engine = create_async_engine(
    DATABASE_URL,
    pool_pre_ping=True,  # Checks connection health before using
    pool_reset_on_return='rollback')

#local session to perform CRUD operations
AsyncSessionLocal = sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False
)

async def get_db():
    async with AsyncSessionLocal() as session:
        yield session

        