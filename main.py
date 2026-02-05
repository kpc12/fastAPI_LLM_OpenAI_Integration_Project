from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI()
client = OpenAI()

# ----------- Models -----------

class TextInput(BaseModel):
    text: str

class ChatInput(BaseModel):
    message: str


# ----------- Summarize Endpoint -----------

@app.post("/summarize")
def summarize(input: TextInput):
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": "You summarize text."},
            {"role": "user", "content": f"Summarize this:\n{input.text}"}
        ]
    )

    return {"summary": response.choices[0].message.content}


# ----------- Chat Endpoint -----------

@app.post("/chat")
def chat(input: ChatInput):
    response = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": input.message}
        ]
    )

    return {"reply": response.choices[0].message.content}
