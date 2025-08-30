from fastapi import FastAPI, WebSocket
from pydantic import BaseModel
import joblib
import pandas as pd
import torch
from transformers import pipeline

app = FastAPI(title="AI Education Platform")

# Load AI models
quiz_generator = pipeline("text-generation", model="gpt2")
tutor_chat = pipeline("text-generation", model="gpt2")

class StudentData(BaseModel):
    name: str
    grade: int
    subjects: list

@app.post("/generate_quiz")
def generate_quiz(data: StudentData):
    prompt = f"Generate a 5-question quiz for a grade {data.grade} student in {', '.join(data.subjects)}"
    quiz = quiz_generator(prompt, max_length=150)[0]['generated_text']
    return {"student": data.name, "quiz": quiz}

@app.websocket("/ws/tutor")
async def chat_with_tutor(websocket: WebSocket):
    await websocket.accept()
    while True:
        msg = await websocket.receive_text()
        ai_reply = tutor_chat(msg, max_length=50)[0]['generated_text']
        await websocket.send_text(ai_reply)
