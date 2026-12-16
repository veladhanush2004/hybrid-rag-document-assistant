
from fastapi import (
    APIRouter,
    UploadFile,
    File,
    HTTPException
)

from backend.schema.rag_schema import (
    QueryRequest,
    QueryResponse,
    UploadResponse
)

from backend.service.rag_service import (
    process_document,
    answer_question
)

router = APIRouter(

    prefix="/api/v1/rag",

    tags=["Hybrid RAG"]

)

@router.post(
    "/upload",
    response_model=UploadResponse
)
async def upload_document(
    file: UploadFile = File(...)
):

    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="Filename is required"
        )

    if not file.filename.lower().endswith(
        (".pdf", ".txt")
    ):

        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported"
        )

    try:

        file_bytes = await file.read()

        if not file_bytes:

            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty"
            )

        count = process_document(
            file_bytes,
            file.filename
        )

        return UploadResponse(

            message="Document uploaded successfully",

            filename=file.filename,

            chunks_created=count

        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    finally:

        await file.close()


@router.post("/query", response_model=QueryResponse)
def query_document(request: QueryRequest):

    try:
        print("Received question:", request.question)

        result = answer_question(request.question)

        print("Generated answer successfully")

        return QueryResponse(
            question=request.question,
            answer=result["answer"],
            sources=result["sources"]
        )

    except Exception as error:

        print("ERROR OCCURRED:", repr(error))

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )