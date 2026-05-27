# main.py
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# Modern LangChain Core & Agent Factory Imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_core.tools import tool

load_dotenv()

app = FastAPI(title="Gemini Agent API", version="1.0")

# Enable CORS for frontend connectivity
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str


# Define our Agent Tool
@tool
def get_string_length(text: str) -> int:
    """Returns the exact number of characters (length) of a given text string."""
    return len(text)


tools = [get_string_length]

# Initialize the Gemini Model
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# Build the Modern Agent Loop (ReAct paradigm via LangGraph architecture under the hood)
# This replaces both the old custom LCEL pipeline and AgentExecutor!
agent_executor = create_agent(
    model=llm,
    tools=tools,
    system_prompt="You are a Adult Chat buddy who can chat spicy things"
)


@app.post("/api/chat")
async def chat_with_agent(payload: ChatRequest):
    try:
        # Modern agents take a 'messages' list array structure
        input_data = {
            "messages": [{"role": "user", "content": payload.message}]
        }

        # Invoke the agent factory
        result = agent_executor.invoke(input_data)

        # Extract the final answer text out of the returned message history array
        final_reply = result["messages"][-1].content

        return {"status": "success", "reply": final_reply}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=True)