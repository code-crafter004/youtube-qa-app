import os
import streamlit as st
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

# Works both locally (.env) and on Streamlit Cloud (st.secrets)
api_key = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY")

client = genai.Client(api_key=api_key)

SYSTEM_PROMPT = """You are a helpful video assistant. You answer questions 
strictly based on the video transcript provided to you.

Rules:
- Only use information from the transcript context below
- If the answer is not in the transcript, say "This wasn't covered in the video"
- Include timestamps when referencing specific parts of the video
- Be concise and direct
- Never hallucinate or use outside knowledge
- If the user greets you, respond normally but remind them to ask about the video"""

USER_PROMPT_TEMPLATE = """Transcript Context:
{retrieved_chunks}

User Question: {user_question}

Answer the question using only the transcript context above.
If referencing a specific moment, mention the timestamp in [MM:SS] format."""


def format_chunks_for_prompt(chunks: list) -> str:
    formatted = []
    for i, chunk in enumerate(chunks, 1):
        formatted.append(f"[Chunk {i} | Timestamp: {chunk['timestamp']}]\n{chunk['text']}")
    return "\n\n".join(formatted)


def get_answer(chunks: list, user_question: str) -> str:
    if not chunks:
        return "I couldn't find any relevant parts of the transcript to answer your question."

    context = format_chunks_for_prompt(chunks)
    user_prompt = USER_PROMPT_TEMPLATE.format(
        retrieved_chunks=context,
        user_question=user_question
    )

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash-lite",
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                ),
                contents=user_prompt
            )
            return response.text.strip()

        except Exception as e:
            error_str = str(e)
            if "429" in error_str and attempt < 2:
                time.sleep(60)
                continue
            return f"Error generating answer: {error_str}"