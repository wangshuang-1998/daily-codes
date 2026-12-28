from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any
from urllib.parse import quote

import redis
import requests
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = "https://api.dingtalk.com"
OAPI_BASE_URL = "https://oapi.dingtalk.com"
REQUEST_TIMEOUT = 10

TOKEN_CACHE_MARGIN_SECONDS = 120
UNION_ID_CACHE_SECONDS = 24 * 60 * 60
READ_CACHE_SECONDS = 60

logger = logging.getLogger(__name__)


class DingTalkAPIError(RuntimeError):
    """Raised when a DingTalk API request fails."""

    def __init__(self, message: str, status_code: int | None = None, error_code: Any = None):
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


class DingTalkTodoClient:
    """DingTalk todo API client with Redis-backed token and response caching."""

    def __init__(
        self,
        app_key: str,
        app_secret: str,
        redis_client: redis.Redis | None = None,
        *,
        session: requests.Session | None = None,
        timeout: int = REQUEST_TIMEOUT,
    ):
        if not app_key or not app_secret:
            raise ValueError("缺少 DINGDING_ID 或 DINGDING_SECRET")

        self.app_key = app_key
        self.app_secret = app_secret
        self.redis = redis_client
        self.session = session or requests.Session()
        self.timeout = timeout
        self._redis_warning_logged = False

    @classmethod
    def from_env(cls) -> "DingTalkTodoClient":
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        redis_client = redis.Redis.from_url(redis_url, decode_responses=True)
        return cls(
            app_key=os.getenv("DINGDING_ID", ""),
            app_secret=os.getenv("DINGDING_SECRET", ""),
            redis_client=redis_client,
        )

    def get_access_token(self) -> str:
        cache_key = self._cache_key("token", self.app_key)
        cached = self._cache_get_json(cache_key)
        if isinstance(cached, str) and cached:
            return cached

        payload = self._send_json(
            "POST",
            f"{API_BASE_URL}/v1.0/oauth2/accessToken",
            action="获取钉钉 accessToken",
            json_body={
                "appKey": self.app_key,
                "appSecret": self.app_secret,
            },
        )
        access_token = payload.get("accessToken")
        if not access_token:
            raise DingTalkAPIError("获取钉钉 accessToken 失败：响应中缺少 accessToken")

        expire_in = int(payload.get("expireIn") or 7200)
        ttl = max(60, expire_in - TOKEN_CACHE_MARGIN_SECONDS)
        self._cache_set_json(cache_key, access_token, ttl)
        return access_token

    def get_union_id(self, staff_id: str) -> str:
        staff_id = (staff_id or "").strip()
        if not staff_id:
            raise DingTalkAPIError("获取 unionId 失败：缺少 staffId")

        cache_key = self._cache_key("union_id", staff_id)
        cached = self._cache_get_json(cache_key)
        if isinstance(cached, str) and cached:
            return cached

        access_token = self.get_access_token()
        payload = self._send_json(
            "POST",
            f"{OAPI_BASE_URL}/topapi/v2/user/get",
            action="获取用户 unionId",
            data={
                "userid": staff_id,
                "access_token": access_token,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded;charset=utf-8"},
        )
        union_id = (payload.get("result") or {}).get("unionid")
        if not union_id:
            raise DingTalkAPIError("获取用户 unionId 失败：响应中缺少 result.unionid")

        self._cache_set_json(cache_key, union_id, UNION_ID_CACHE_SECONDS)
        return union_id

    def create_todo_task(
        self,
        union_id: str,
        body: dict[str, Any],
        *,
        operator_id: str | None = None,
    ) -> dict[str, Any]:
        result = self._todo_request(
            "POST",
            union_id,
            "/tasks",
            action="创建待办",
            json_body=body,
            params={"operatorId": operator_id},
        )
        self._invalidate_todo_cache(union_id)
        return result

    def get_todo_task(self, union_id: str, task_id: str) -> dict[str, Any]:
        self._require_value(union_id, "查询待办", "unionId")
        self._require_value(task_id, "查询待办", "taskId")
        return self._cached_todo_read(
            union_id,
            "get_task",
            {"taskId": task_id},
            lambda: self._todo_request(
                "GET",
                union_id,
                f"/tasks/{quote(task_id, safe='')}",
                action="查询待办",
            ),
        )

    def query_todo_tasks(
        self,
        union_id: str,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        query_body = body or {}
        self._require_value(union_id, "查询待办列表", "unionId")
        return self._cached_todo_read(
            union_id,
            "query_tasks",
            query_body,
            lambda: self._todo_request(
                "POST",
                union_id,
                "/tasks/list",
                action="查询待办列表",
                json_body=query_body,
            ),
        )

    def count_todo_tasks(
        self,
        union_id: str,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        query_body = body or {}
        self._require_value(union_id, "查询待办计数", "unionId")
        return self._cached_todo_read(
            union_id,
            "count_tasks",
            query_body,
            lambda: self._todo_request(
                "POST",
                union_id,
                "/tasks/count",
                action="查询待办计数",
                json_body=query_body,
            ),
        )

    def update_todo_task(
        self,
        union_id: str,
        task_id: str,
        body: dict[str, Any],
        *,
        operator_id: str | None = None,
    ) -> dict[str, Any]:
        self._require_value(union_id, "更新待办", "unionId")
        self._require_value(task_id, "更新待办", "taskId")
        result = self._todo_request(
            "PUT",
            union_id,
            f"/tasks/{quote(task_id, safe='')}",
            action="更新待办",
            json_body=body,
            params={"operatorId": operator_id},
        )
        self._invalidate_todo_cache(union_id)
        return result

    def update_todo_task_executor_status(
        self,
        union_id: str,
        task_id: str,
        executor_status_list: list[dict[str, Any]],
        *,
        operator_id: str | None = None,
    ) -> dict[str, Any]:
        self._require_value(union_id, "更新待办执行者状态", "unionId")
        self._require_value(task_id, "更新待办执行者状态", "taskId")
        result = self._todo_request(
            "PUT",
            union_id,
            f"/tasks/{quote(task_id, safe='')}/executorStatus",
            action="更新待办执行者状态",
            json_body={"executorStatusList": executor_status_list},
            params={"operatorId": operator_id},
        )
        self._invalidate_todo_cache(union_id)
        return result

    def delete_todo_task(
        self,
        union_id: str,
        task_id: str,
        *,
        operator_id: str | None = None,
    ) -> dict[str, Any]:
        self._require_value(union_id, "删除待办", "unionId")
        self._require_value(task_id, "删除待办", "taskId")
        result = self._todo_request(
            "DELETE",
            union_id,
            f"/tasks/{quote(task_id, safe='')}",
            action="删除待办",
            params={"operatorId": operator_id},
        )
        self._invalidate_todo_cache(union_id)
        return result

    def hide_user_todo_task(self, union_id: str, task_id: str) -> dict[str, Any]:
        self._require_value(union_id, "隐藏用户待办", "unionId")
        self._require_value(task_id, "隐藏用户待办", "taskId")
        result = self._todo_request(
            "DELETE",
            union_id,
            f"/tasks/{quote(task_id, safe='')}/hide",
            action="隐藏用户待办",
        )
        self._invalidate_todo_cache(union_id)
        return result

    def get_todo_task_by_source_id(
        self,
        union_id: str,
        source_id: str,
    ) -> dict[str, Any]:
        self._require_value(union_id, "按来源 ID 查询待办", "unionId")
        self._require_value(source_id, "按来源 ID 查询待办", "sourceId")
        return self._cached_todo_read(
            union_id,
            "get_task_by_source",
            {"sourceId": source_id},
            lambda: self._todo_request(
                "GET",
                union_id,
                f"/tasks/sources/{quote(source_id, safe='')}",
                action="按来源 ID 查询待办",
            ),
        )

    def get_todo_task_detail(self, union_id: str, task_id: str) -> dict[str, Any]:
        self._require_value(union_id, "查询待办详情", "unionId")
        self._require_value(task_id, "查询待办详情", "taskId")
        return self._cached_todo_read(
            union_id,
            "get_task_detail",
            {"taskId": task_id},
            lambda: self._send_authenticated(
                "GET",
                f"/v1.0/todo/exclusive/users/{quote(union_id, safe='')}/tasks/"
                f"{quote(task_id, safe='')}",
                action="查询待办详情",
            ),
        )

    def _todo_request(
        self,
        method: str,
        union_id: str,
        suffix: str,
        *,
        action: str,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._require_value(union_id, action, "unionId")
        path = f"/v1.0/todo/users/{quote(union_id, safe='')}{suffix}"
        return self._send_authenticated(
            method,
            path,
            action=action,
            json_body=json_body,
            params=params,
        )

    def _send_authenticated(
        self,
        method: str,
        path: str,
        *,
        action: str,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        access_token = self.get_access_token()
        return self._send_json(
            method,
            f"{API_BASE_URL}{path}",
            action=action,
            json_body=json_body,
            params=params,
            headers={
                "x-acs-dingtalk-access-token": access_token,
                "Content-Type": "application/json",
            },
        )

    def _send_json(
        self,
        method: str,
        url: str,
        *,
        action: str,
        json_body: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        request_kwargs: dict[str, Any] = {
            "headers": headers or {},
            "timeout": self.timeout,
        }
        if json_body is not None:
            request_kwargs["json"] = json_body
        if data is not None:
            request_kwargs["data"] = data
        clean_params = self._compact(params)
        if clean_params:
            request_kwargs["params"] = clean_params

        try:
            response = self.session.request(method, url, **request_kwargs)
        except requests.RequestException as exc:
            raise DingTalkAPIError(f"{action}失败：网络请求异常：{exc}") from exc

        return self._decode_response(response, action)

    @staticmethod
    def _decode_response(response: requests.Response, action: str) -> dict[str, Any]:
        status_code = response.status_code
        content = getattr(response, "content", None)
        try:
            payload = {} if content == b"" or content == "" else response.json()
        except ValueError as exc:
            raise DingTalkAPIError(
                f"{action}失败：HTTP {status_code}，返回内容不是有效 JSON",
                status_code=status_code,
            ) from exc

        if not isinstance(payload, dict):
            payload = {"data": payload}

        error_code = payload.get("code") or payload.get("errcode")
        detail = payload.get("message") or payload.get("errmsg") or str(payload)

        if not getattr(response, "ok", 200 <= status_code < 400):
            raise DingTalkAPIError(
                f"{action}失败：{detail}",
                status_code=status_code,
                error_code=error_code,
            )

        if error_code not in (None, 0, "0"):
            raise DingTalkAPIError(
                f"{action}失败：{detail}",
                status_code=status_code,
                error_code=error_code,
            )

        return payload

    def _cached_todo_read(
        self,
        union_id: str,
        scope: str,
        params: dict[str, Any],
        loader,
    ) -> dict[str, Any]:
        version = self._todo_cache_version(union_id)
        cache_key = self._cache_key(
            "todo_read",
            union_id,
            version,
            scope,
            self._stable_hash(params),
        )
        cached = self._cache_get_json(cache_key)
        if isinstance(cached, dict):
            return cached

        result = loader()
        self._cache_set_json(cache_key, result, READ_CACHE_SECONDS)
        return result

    def _todo_cache_version(self, union_id: str) -> int:
        key = self._cache_key("todo_version", union_id)
        value = self._cache_get_raw(key)
        if value in (None, ""):
            return 0
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    def _invalidate_todo_cache(self, union_id: str) -> None:
        if self.redis is None:
            return
        key = self._cache_key("todo_version", union_id)
        try:
            self.redis.incr(key)
        except Exception as exc:
            self._log_redis_error(exc)

    def _cache_get_json(self, key: str) -> Any:
        raw = self._cache_get_raw(key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return None

    def _cache_get_raw(self, key: str) -> Any:
        if self.redis is None:
            return None
        try:
            return self.redis.get(key)
        except Exception as exc:
            self._log_redis_error(exc)
            return None

    def _cache_set_json(self, key: str, value: Any, ttl: int) -> None:
        if self.redis is None:
            return
        try:
            self.redis.setex(key, ttl, json.dumps(value, ensure_ascii=False))
        except Exception as exc:
            self._log_redis_error(exc)

    def _log_redis_error(self, exc: Exception) -> None:
        if not self._redis_warning_logged:
            logger.warning("Redis 不可用，已降级为直接调用钉钉接口：%s", exc)
            self._redis_warning_logged = True

    @staticmethod
    def _compact(values: dict[str, Any] | None) -> dict[str, Any]:
        return {key: value for key, value in (values or {}).items() if value is not None}

    @staticmethod
    def _require_value(value: str, action: str, field_name: str) -> None:
        if not value:
            raise DingTalkAPIError(f"{action}失败：缺少 {field_name}")

    def _cache_key(self, namespace: str, *parts: Any) -> str:
        suffix = ":".join(str(part) for part in parts)
        return f"dingtalk:{namespace}:{self._stable_hash(self.app_key)}:{suffix}"

    @staticmethod
    def _stable_hash(value: Any) -> str:
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(value.encode("utf-8")).hexdigest()
