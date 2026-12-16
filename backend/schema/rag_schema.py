
from pydantic import BaseModel, Field
from typing import List

class QueryRequest(BaseModel):

    question: str = Field(
        min_length=2,
        max_length=2000,
        description="Question asked by the user"
    )

class QueryResponse(BaseModel):

    question: str

    answer: str

    sources: List[str]

class UploadResponse(BaseModel):

    message: str

    filename: str

    chunks_created: int