
from io import BytesIO

from pypdf import PdfReader

def extract_text(file_bytes: bytes, filename: str):

    extension = filename.lower().split(".")[-1]

    if extension == "pdf":

        reader = PdfReader(BytesIO(file_bytes))

        text = ""

        for page in reader.pages:

            page_text = page.extract_text() or ""

            text += page_text + "\n"

        return text

    elif extension == "txt":

        return file_bytes.decode("utf-8")

    else:

        raise ValueError(
            "Only PDF and TXT files are supported"
        )

def split_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50
):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():

            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks