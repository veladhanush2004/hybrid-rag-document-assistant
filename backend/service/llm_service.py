import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing from .env")

client = Groq(api_key=GROQ_API_KEY)

def generate_answer(question: str, context: str):

    prompt = f"""
You are a helpful document-based AI assistant.

Your job is to answer questions using the
information provided in the context.

Rules:
1. Use only the provided context.
2. Do not invent information.
3. If the answer is not available in the context,
   say that the information is not available
   in the uploaded documents.
4. Provide a clear and simple explanation.
5. Keep your answer concise and relevant.
6. Do not repeat unnecessary information.

CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    response = client.chat.completions.create(

        model=GROQ_MODEL,

        messages=[

            {
                "role": "system",

                "content": (
                    "You are a precise RAG assistant. "
                    "Answer using the supplied document context."
                )
            },

            {
                "role": "user",

                "content": prompt
            }

        ],

        temperature=0.2,

        max_completion_tokens=512

    )

    answer = response.choices[0].message.content

    return answer