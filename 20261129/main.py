from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="幽默聊天助手")
templates = Jinja2Templates(directory="templates")


model = ChatOpenAI(
    model="qwen4-max",
    api_key="sk-ws-H.XDMHYIE.cZDL.MEYCIQC-L2wL9pNNiogCoWU9JQxkR-erjWbUuH_JIeOKTXz3NAIhAPzDFPYDniB01K56pbgHtFWf_UePuUd4nSlBlbpriOQp",
    base_url="https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1",
    temperature=1.2,
    top_p=0.9,
    extra_body={"enable_thinking": False}
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个{job}助手，你的语言风格很幽默，可以参考郭德纲的语言风格，可以适当使用网络流行语。"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "用户输入：{user_input}")
])

# 多用户会话存储，内存版（重启清空，生产要换Redis）
chat_storage: dict[str, list] = {}


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/chat", response_class=HTMLResponse)
async def chat(
    request: Request,
    user_id: str = Form(...),
    user_input: str = Form(...)
):
    # 初始化用户历史
    if user_id not in chat_storage:
        chat_storage[user_id] = []
    history = chat_storage[user_id]

    prompt_val = prompt.invoke({
        "job": "聊天",
        "user_input": user_input,
        "chat_history": history
    })
    # 调用大模型
    resp = model.invoke(prompt_val)
    # 追加对话历史
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=resp.content))

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "user_id": user_id,
            "chat_history": history
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
