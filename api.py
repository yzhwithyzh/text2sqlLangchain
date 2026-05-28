"""
Text-to-SQL API 服务
启动: uvicorn api:app --host 0.0.0.0 --port 8000
"""

import json
import os
import uuid
import asyncio
from functools import lru_cache
from pathlib import Path

# 禁用 tqdm 进度条，避免 Windows debugpy 环境下 OSError
os.environ.setdefault("TQDM_DISABLE", "1")

from dotenv import load_dotenv
from fastapi import FastAPI, Depends, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# 项目目录
PROJECT_DIR = Path(__file__).parent
load_dotenv(PROJECT_DIR / ".env")

app = FastAPI(title="信动AI问数 API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- 认证 ---

def verify_api_key(x_api_key: str = Header(None)):
    """API Key 校验。环境变量 API_KEY 未设置时跳过校验。"""
    expected = os.environ.get("API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid API key")


# --- 单例（替代 st.cache_resource） ---

@lru_cache(maxsize=1)
def _get_toolkit():
    from wren_langchain_local import WrenToolkit
    return WrenToolkit.from_project(str(PROJECT_DIR))


@lru_cache(maxsize=1)
def _get_checkpointer():
    import sqlite3
    from langgraph.checkpoint.sqlite import SqliteSaver
    db_path = PROJECT_DIR / ".wren" / "checkpoints.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    return SqliteSaver(conn)


@lru_cache(maxsize=1)
def _get_agent():
    from langchain.agents import create_agent
    from langchain.agents.middleware.summarization import SummarizationMiddleware

    toolkit = _get_toolkit()
    tools = toolkit.get_tools()

    model_name = os.environ.get("LLM_MODEL", "gpt-5.4")
    model_str = f"openai:{model_name}" if ":" not in model_name else model_name

    system_prompt = toolkit.system_prompt(tools=tools)

    return create_agent(
        model=model_str,
        tools=tools,
        system_prompt=system_prompt,
        checkpointer=_get_checkpointer(),
        middleware=[
            SummarizationMiddleware(
                model=model_str,
                trigger=("messages", 30),
                keep=("messages", 10),
            ),
        ],
    )


# --- 请求/响应模型 ---

class ChatRequest(BaseModel):
    question: str = Field(..., description="自然语言问题")
    thread_id: str | None = Field(None, description="会话 ID，不传则自动创建")


class ChatResponse(BaseModel):
    answer: str = Field(..., description="AI 回答")
    thread_id: str = Field(..., description="会话 ID，用于多轮对话")
    tool_calls: list[dict] = Field(default_factory=list, description="工具调用记录")


class SessionResponse(BaseModel):
    thread_id: str


# --- 端点 ---

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/sessions", response_model=SessionResponse)
def create_session(_=Depends(verify_api_key)):
    """创建新会话，返回 thread_id。"""
    return SessionResponse(thread_id=str(uuid.uuid4()))


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, _=Depends(verify_api_key)):
    """同步问答：发送问题，等待完整回答后返回。"""
    thread_id = req.thread_id or str(uuid.uuid4())
    agent = _get_agent()

    inputs = {"messages": [{"role": "user", "content": req.question}]}
    config = {"configurable": {"thread_id": thread_id}}

    final_content = ""
    tool_calls_log = []

    def _run():
        nonlocal final_content
        for chunk in agent.stream(inputs, config=config, stream_mode="updates"):
            for node_name, node_output in chunk.items():
                if node_output is None:
                    continue
                for msg in node_output.get("messages", []):
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        for tc in msg.tool_calls:
                            tool_calls_log.append({
                                "tool": tc["name"],
                                "args": tc["args"],
                            })
                    if hasattr(msg, "content") and msg.content:
                        if node_name == "model" and not (
                            hasattr(msg, "tool_calls") and msg.tool_calls
                        ):
                            final_content = msg.content

    await asyncio.to_thread(_run)

    return ChatResponse(
        answer=final_content or "Agent 未生成回答",
        thread_id=thread_id,
        tool_calls=tool_calls_log,
    )


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, _=Depends(verify_api_key)):
    """流式问答（SSE）：实时推送 Agent 的每一步输出。

    事件类型:
    - tool_call: 工具调用 {"tool": "...", "args": {...}}
    - content:   中间文本片段 {"node": "...", "text": "..."}
    - answer:    最终回答 {"text": "...", "thread_id": "..."}
    - error:     错误信息 {"message": "..."}
    """
    thread_id = req.thread_id or str(uuid.uuid4())
    agent = _get_agent()

    inputs = {"messages": [{"role": "user", "content": req.question}]}
    config = {"configurable": {"thread_id": thread_id}}

    async def event_generator():
        final_content = ""
        try:
            for chunk in agent.stream(inputs, config=config, stream_mode="updates"):
                for node_name, node_output in chunk.items():
                    if node_output is None:
                        continue
                    for msg in node_output.get("messages", []):
                        if hasattr(msg, "tool_calls") and msg.tool_calls:
                            for tc in msg.tool_calls:
                                data = json.dumps(
                                    {"tool": tc["name"], "args": tc["args"]},
                                    ensure_ascii=False,
                                )
                                yield f"event: tool_call\ndata: {data}\n\n"

                        if hasattr(msg, "content") and msg.content:
                            is_final = node_name == "model" and not (
                                hasattr(msg, "tool_calls") and msg.tool_calls
                            )
                            if is_final:
                                final_content = msg.content

                            data = json.dumps(
                                {"node": node_name, "text": msg.content},
                                ensure_ascii=False,
                            )
                            yield f"event: content\ndata: {data}\n\n"

                        # 让出事件循环，避免阻塞
                        await asyncio.sleep(0)

        except Exception as e:
            data = json.dumps({"message": str(e)}, ensure_ascii=False)
            yield f"event: error\ndata: {data}\n\n"
            return

        data = json.dumps(
            {"text": final_content or "Agent 未生成回答", "thread_id": thread_id},
            ensure_ascii=False,
        )
        yield f"event: answer\ndata: {data}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
