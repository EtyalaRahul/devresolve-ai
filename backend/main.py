from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agent import ask_agent


app = FastAPI(
    title="DevResolve AI",
    version="1.0.0"
)


# Request schema
class ChatRequest(BaseModel):
    message: str


# Response schema
class ChatResponse(BaseModel):
    answer: str


@app.get("/")
def home():
    return {"message": "DevResolve AI is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    try:
        answer = ask_agent(request.message)

        return ChatResponse(answer=answer)

    except Exception as e:
        print(f"Agent error: {e}")

        raise HTTPException(
            status_code=500,
            detail="Failed to generate response"
        )