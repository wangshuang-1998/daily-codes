import json
import os
from typing import Any

from deepagents import create_deep_agent
from dotenv import load_dotenv
from langchain.tools import ToolRuntime, tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from dingtalk_todo_api import DingTalkAPIError, DingTalkTodoClient

load_dotenv()

TODO_AGENT_SYSTEM_PROMPT = """你是钉钉待办管理助手，只能管理当前发送人的钉钉待办。

规则：
1. 必须通过提供的待办工具执行操作，不能假装已经创建、修改或删除了待办。
2. 工具返回 ok=false 时，向用户说明失败原因，不要编造成功结果。
3. 不确定 task_id 时，先调用 query_todos 查询，再执行更新、完成或删除。
4. due_time 使用 Unix 毫秒时间戳；用户给出“明天下午三点”等时间时，转换成毫秒时间戳。
5. 删除或隐藏待办前确认用户已经给出明确的 task_id；用户表述含糊时先查询并让用户确认。
6. 回复保持简洁，使用中文，并在创建或查询到待办时给出 task_id 和标题。
"""


class TodoAgentContext(BaseModel):
    """每次 DeepAgent 调用对应的钉钉发送人。"""

    staff_id: str = Field(description="当前钉钉消息发送人的 senderStaffId")


def build_chat_model() -> ChatOpenAI:
    model_name = (
        os.getenv("MODEL_NAME")
        or os.getenv("COURSE_MODEL")
        or os.getenv("OPENAI_MODEL")
    )
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("DEEPAGENT_API_KEY")
    base_url = os.getenv("BASE_URL") or os.getenv("OPENAI_BASE_URL")

    missing = []
    if not model_name:
        missing.append("MODEL_NAME")
    if not api_key:
        missing.append("OPENAI_API_KEY")
    if missing:
        raise RuntimeError(
            "DeepAgent 模型配置缺失："
            + "、".join(missing)
            + "。请在 .env 中配置后重试。"
        )

    kwargs: dict[str, Any] = {
        "model": model_name,
        "api_key": api_key,
        "temperature": 0,
        "timeout": 60,
        "max_retries": 1,
        "use_responses_api": False,
    }
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


def _runtime_staff_id(runtime: ToolRuntime[TodoAgentContext]) -> str:
    context = runtime.context
    staff_id = getattr(context, "staff_id", None)
    if not staff_id and isinstance(context, dict):
        staff_id = context.get("staff_id")
    if not staff_id:
        raise DingTalkAPIError("工具调用缺少当前用户 staffId")
    return str(staff_id)


def _success(action: str, data: Any) -> str:
    return json.dumps(
        {"ok": True, "action": action, "data": data},
        ensure_ascii=False,
        default=str,
    )


def _failure(action: str, exc: Exception) -> str:
    return json.dumps(
        {"ok": False, "action": action, "error": str(exc)},
        ensure_ascii=False,
    )


def build_todo_tools(client: DingTalkTodoClient) -> list:
    """Create the 10 DeepAgent tools backed by DingTalkTodoClient."""

    def union_id_for(runtime: ToolRuntime[TodoAgentContext]) -> str:
        return client.get_union_id(_runtime_staff_id(runtime))

    @tool
    def create_todo(
        runtime: ToolRuntime[TodoAgentContext],
        subject: str,
        description: str = "",
        due_time: int | None = None,
        executor_ids: list[str] | None = None,
        participant_ids: list[str] | None = None,
    ) -> str:
        """为当前用户创建钉钉待办。subject 是标题，due_time 是毫秒时间戳。"""
        action = "创建待办"
        try:
            union_id = union_id_for(runtime)
            body: dict[str, Any] = {"subject": subject.strip()}
            if description.strip():
                body["description"] = description.strip()
            if due_time is not None:
                body["dueTime"] = due_time
            if executor_ids:
                body["executorIds"] = executor_ids
            if participant_ids:
                body["participantIds"] = participant_ids
            data = client.create_todo_task(
                union_id,
                body,
                operator_id=union_id,
            )
            return _success(action, data)
        except Exception as exc:
            return _failure(action, exc)

    @tool
    def get_todo(
        runtime: ToolRuntime[TodoAgentContext],
        task_id: str,
    ) -> str:
        """根据 task_id 查询当前用户的一条钉钉待办。"""
        action = "查询待办"
        try:
            data = client.get_todo_task(union_id_for(runtime), task_id)
            return _success(action, data)
        except Exception as exc:
            return _failure(action, exc)

    @tool
    def query_todos(
        runtime: ToolRuntime[TodoAgentContext],
        is_done: bool | None = None,
        next_token: str | None = None,
        category: str | None = None,
        from_due_time: int | None = None,
        to_due_time: int | None = None,
        order_by: str | None = None,
        order_direction: str | None = None,
        role_types: list[list[str]] | None = None,
        is_recycled: bool | None = None,
    ) -> str:
        """分页查询当前用户的钉钉待办列表，可按完成状态和截止时间过滤。"""
        action = "查询待办列表"
        try:
            body = {
                key: value
                for key, value in {
                    "isDone": is_done,
                    "nextToken": next_token,
                    "category": category,
                    "fromDueTime": from_due_time,
                    "toDueTime": to_due_time,
                    "orderBy": order_by,
                    "orderDirection": order_direction,
                    "roleTypes": role_types,
                    "isRecycled": is_recycled,
                }.items()
                if value is not None
            }
            data = client.query_todo_tasks(union_id_for(runtime), body)
            return _success(action, data)
        except Exception as exc:
            return _failure(action, exc)

    @tool
    def count_todos(
        runtime: ToolRuntime[TodoAgentContext],
        is_done: bool | None = None,
        from_due_time: int | None = None,
        to_due_time: int | None = None,
        role_types: list[list[str]] | None = None,
        is_recycled: bool | None = None,
        todo_type: str | None = None,
    ) -> str:
        """统计当前用户符合条件的钉钉待办数量。"""
        action = "查询待办计数"
        try:
            body = {
                key: value
                for key, value in {
                    "isDone": is_done,
                    "fromDueTime": from_due_time,
                    "toDueTime": to_due_time,
                    "roleTypes": role_types,
                    "isRecycled": is_recycled,
                    "todoType": todo_type,
                }.items()
                if value is not None
            }
            data = client.count_todo_tasks(union_id_for(runtime), body)
            return _success(action, data)
        except Exception as exc:
            return _failure(action, exc)

    @tool
    def update_todo(
        runtime: ToolRuntime[TodoAgentContext],
        task_id: str,
        subject: str | None = None,
        description: str | None = None,
        done: bool | None = None,
        due_time: int | None = None,
        executor_ids: list[str] | None = None,
        participant_ids: list[str] | None = None,
    ) -> str:
        """更新待办；done=True 可把待办标记为完成，done=False 可重新打开。"""
        action = "更新待办"
        try:
            union_id = union_id_for(runtime)
            body = {
                key: value
                for key, value in {
                    "subject": subject.strip() if subject is not None else None,
                    "description": (
                        description.strip() if description is not None else None
                    ),
                    "done": done,
                    "dueTime": due_time,
                    "executorIds": executor_ids,
                    "participantIds": participant_ids,
                }.items()
                if value is not None
            }
            if not body:
                raise DingTalkAPIError("没有提供需要更新的字段")
            data = client.update_todo_task(
                union_id,
                task_id,
                body,
                operator_id=union_id,
            )
            return _success(action, data)
        except Exception as exc:
            return _failure(action, exc)

    @tool
    def update_todo_executor_status(
        runtime: ToolRuntime[TodoAgentContext],
        task_id: str,
        executor_status_list: list[dict[str, Any]],
    ) -> str:
        """更新执行者状态。列表项格式为 {"id": "用户unionId", "isDone": true/false}。"""
        action = "更新待办执行者状态"
        try:
            union_id = union_id_for(runtime)
            data = client.update_todo_task_executor_status(
                union_id,
                task_id,
                executor_status_list,
                operator_id=union_id,
            )
            return _success(action, data)
        except Exception as exc:
            return _failure(action, exc)

    @tool
    def delete_todo(
        runtime: ToolRuntime[TodoAgentContext],
        task_id: str,
    ) -> str:
        """永久删除指定 task_id 的钉钉待办。仅在用户明确要求删除时调用。"""
        action = "删除待办"
        try:
            union_id = union_id_for(runtime)
            data = client.delete_todo_task(
                union_id,
                task_id,
                operator_id=union_id,
            )
            return _success(action, data)
        except Exception as exc:
            return _failure(action, exc)

    @tool
    def hide_todo(
        runtime: ToolRuntime[TodoAgentContext],
        task_id: str,
    ) -> str:
        """从当前用户的待办视图隐藏待办，不删除其他执行者看到的任务。"""
        action = "隐藏待办"
        try:
            data = client.hide_user_todo_task(union_id_for(runtime), task_id)
            return _success(action, data)
        except Exception as exc:
            return _failure(action, exc)

    @tool
    def get_todo_by_source_id(
        runtime: ToolRuntime[TodoAgentContext],
        source_id: str,
    ) -> str:
        """通过业务来源 source_id 查询当前用户的钉钉待办。"""
        action = "按来源 ID 查询待办"
        try:
            data = client.get_todo_task_by_source_id(
                union_id_for(runtime),
                source_id,
            )
            return _success(action, data)
        except Exception as exc:
            return _failure(action, exc)

    @tool
    def get_todo_detail(
        runtime: ToolRuntime[TodoAgentContext],
        task_id: str,
    ) -> str:
        """查询当前用户指定待办的完整详情，包括执行者状态和卡片信息。"""
        action = "查询待办详情"
        try:
            data = client.get_todo_task_detail(union_id_for(runtime), task_id)
            return _success(action, data)
        except Exception as exc:
            return _failure(action, exc)

    return [
        create_todo,
        get_todo,
        query_todos,
        count_todos,
        update_todo,
        update_todo_executor_status,
        delete_todo,
        hide_todo,
        get_todo_by_source_id,
        get_todo_detail,
    ]


def build_todo_agent(
    client: DingTalkTodoClient | None = None,
    model: Any | None = None,
):
    client = client or DingTalkTodoClient.from_env()
    model = model or build_chat_model()
    tools = build_todo_tools(client)
    agent = create_deep_agent(
        model=model,
        tools=tools,
        context_schema=TodoAgentContext,
        system_prompt=TODO_AGENT_SYSTEM_PROMPT,
        name="dingtalk-todo-agent",
    )
    return agent, tools


class TodoDeepAgent:
    """Application-facing wrapper around the DeepAgent todo graph."""

    def __init__(
        self,
        client: DingTalkTodoClient | None = None,
        model: Any | None = None,
    ):
        self.client = client or DingTalkTodoClient.from_env()
        self.agent, self.tools = build_todo_agent(client=self.client, model=model)

    @classmethod
    def from_env(cls) -> "TodoDeepAgent":
        return cls()

    def ask(self, message: str, staff_id: str) -> str:
        result = self.agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            context=TodoAgentContext(staff_id=staff_id),
            config={"recursion_limit": 12},
        )
        messages = result.get("messages") or []
        if not messages:
            raise RuntimeError("DeepAgent 未返回任何消息")
        return self._message_text(messages[-1])

    @staticmethod
    def _message_text(message: Any) -> str:
        text = getattr(message, "text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()

        content = getattr(message, "content", message)
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("text"):
                    parts.append(str(item["text"]))
            return "\n".join(parts).strip()
        return str(content).strip()
