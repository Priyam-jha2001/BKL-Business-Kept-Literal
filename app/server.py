import time
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.infer import load_tuned_model, simplify

app = FastAPI()
model, tokenizer = load_tuned_model()


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[Message]


@app.post("/v1/chat/completions")
def chat_completions(request: ChatRequest):
    try:
        text = simplify(model, tokenizer, request.messages[-1].content, request.model)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
    }


app.mount("/", StaticFiles(directory="app/static", html=True), name="static")
