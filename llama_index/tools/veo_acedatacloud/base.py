"""Veo native LlamaIndex tools."""

from __future__ import annotations

import os
from typing import Any, Literal, get_args
from urllib.parse import urlsplit

from acedatacloud import AceDataCloud, AsyncAceDataCloud
from llama_index.core.tools.tool_spec.base import BaseToolSpec

API_BASE = "https://api.acedata.cloud"
MEDIA_KEYS = ("video_url",)


def _required(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must contain text")
    return value.strip()


def _token(api_token: str | None) -> str:
    token = _required(
        api_token if api_token is not None else os.environ.get("ACEDATACLOUD_API_TOKEN", ""),
        "ACEDATACLOUD_API_TOKEN",
    )
    if token.lower().startswith("bearer ") or token.startswith("platform-"):
        raise ValueError("Use the raw application API key from the Ace Data Cloud Applications console")
    return token


_PENDING = {"pending", "processing", "queued", "running", "submitted", "streaming", "in_progress"}
_FAILED = {"failed", "failure", "error", "cancelled", "canceled", "rejected"}
_DONE = {"succeeded", "success", "completed", "complete", "finished"}


def _public_url(value: str) -> str:
    url = _required(value, "media URL")
    parsed = urlsplit(url)
    if parsed.scheme not in {"https", "http"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Use a public HTTP(S) URL without embedded credentials")
    return url


def _submitted(raw: dict[str, Any]) -> dict[str, Any]:
    task_id = raw.get("task_id")
    if not isinstance(task_id, str) or not task_id or raw.get("success") is False or raw.get("error"):
        raise RuntimeError(
            "Submission returned no usable task ID. Inspect request history before sending another request."
        )
    return {"task_id": task_id, "status": "pending", "media_urls": []}


def _task_result(task_id: str, record: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"task_id": task_id, "status": "pending", "media_urls": []}
    if not record:
        return {**result, "status": "not_found"}

    response = record.get("response") if "response" in record else record
    if response is None:
        response = {}
    if not isinstance(response, dict):
        raise RuntimeError("Task endpoint returned an invalid response")
    if any(
        value is not None and value != task_id
        for value in (record.get("id"), record.get("task_id"), response.get("task_id"))
    ):
        raise ValueError("Task response ID differs from the requested ID")

    trace_id = record.get("trace_id") or response.get("trace_id")
    if trace_id:
        result["trace_id"] = trace_id
    states = _states(record) | _states(response)
    error = record.get("error") or response.get("error")
    if states & _FAILED or error or response.get("success") is False:
        result["status"] = "failed"
        if isinstance(error, dict) and isinstance(error.get("code"), str):
            result["error_code"] = error["code"]
        return result

    progress = response.get("progress")
    if states & _PENDING or (isinstance(progress, (int, float)) and progress < 100):
        return result

    data = response.get("data")
    items = [item for item in data if isinstance(item, dict)] if isinstance(data, list) else [response]
    item_states = [_states(item) for item in items]
    if item_states and all(state & _FAILED for state in item_states):
        return {**result, "status": "failed"}
    if any(state & _PENDING for state in item_states):
        return result

    if not (states & _DONE or any(state & _DONE for state in item_states) or response.get("success") is True):
        return result
    urls = []
    for item, state in zip(items, item_states, strict=True):
        if not state & _FAILED:
            for key in MEDIA_KEYS:
                url = item.get(key)
                if isinstance(url, str) and url:
                    try:
                        validated = _public_url(url)
                    except ValueError:
                        continue
                    if validated not in urls:
                        urls.append(validated)
    if not urls:
        raise RuntimeError("Completed task has no usable media URL. Inspect the original task in request history.")
    return {**result, "status": "succeeded", "media_urls": urls}


def _states(item: dict[str, Any]) -> set[str]:
    return {str(item.get(key, "")).lower() for key in ("status", "state")}


VeoModel = Literal["veo3", "veo3-fast", "veo31", "veo31-fast", "veo31-fast-ingredients"]


def _generation(
    prompt: str,
    model: VeoModel,
    image_urls: list[str] | None,
    aspect_ratio: str,
    resolution: str | None,
) -> dict[str, Any]:
    if model not in get_args(VeoModel):
        raise ValueError("Select a supported Veo model")
    if aspect_ratio not in {"16:9", "9:16"} or resolution not in {None, "1080p", "4k", "gif"}:
        raise ValueError("Select a supported Veo aspect ratio and resolution")
    if resolution == "4k" and model != "veo31":
        raise ValueError("Veo 4k generation requires the veo31 model")
    images = [] if image_urls is None else [_public_url(url) for url in image_urls]
    if model == "veo31-fast-ingredients":
        if not 1 <= len(images) <= 3:
            raise ValueError("The ingredients model requires one to three image URLs")
        action = "ingredients2video"
    else:
        if len(images) > 2:
            raise ValueError("Frame generation accepts at most two ordered image URLs")
        action = "image2video" if images else "text2video"
    return {
        "prompt": _required(prompt, "prompt"),
        "model": model,
        "action": action,
        "image_urls": images or None,
        "aspect_ratio": aspect_ratio,
        "resolution": resolution,
        "async_": True,
    }


class VeoToolSpec(BaseToolSpec):
    """Veo generation and task retrieval via Ace Data Cloud."""

    spec_functions = [("veo_generate_video", "aveo_generate_video"), ("veo_get_task", "aveo_get_task")]

    def __init__(self, api_token: str | None = None) -> None:
        token = _token(api_token)
        self._client = AceDataCloud(api_token=token, base_url=API_BASE, max_retries=0)
        self._async_client = AsyncAceDataCloud(api_token=token, base_url=API_BASE, max_retries=0)

    def close(self) -> None:
        """Close synchronous HTTP connections."""
        self._client.close()

    async def aclose(self) -> None:
        """Close asynchronous HTTP connections."""
        await self._async_client.close()

    def veo_generate_video(
        self,
        prompt: str,
        model: VeoModel,
        image_urls: list[str] | None = None,
        aspect_ratio: Literal["16:9", "9:16"] = "16:9",
        resolution: Literal["1080p", "4k", "gif"] | None = None,
    ) -> dict[str, Any]:
        """Submit Veo video generation once from a prompt, ordered frames, or reference ingredients.

        This request can consume credits. Save the task ID for veo_get_task.
        """
        request = _generation(prompt, model, image_urls, aspect_ratio, resolution)
        return _submitted(self._client.veo.generate(**request))

    def veo_get_task(self, task_id: str) -> dict[str, Any]:
        """Retrieve the original Veo task and return media URLs when it succeeds."""
        task_id = _required(task_id, "task_id")
        result = self._client.tasks.get(task_id, service="veo")
        return _task_result(task_id, result)

    async def aveo_generate_video(
        self,
        prompt: str,
        model: VeoModel,
        image_urls: list[str] | None = None,
        aspect_ratio: Literal["16:9", "9:16"] = "16:9",
        resolution: Literal["1080p", "4k", "gif"] | None = None,
    ) -> dict[str, Any]:
        """Submit Veo video generation once from a prompt, ordered frames, or reference ingredients.

        This request can consume credits. Save the task ID for veo_get_task.
        """
        request = _generation(prompt, model, image_urls, aspect_ratio, resolution)
        return _submitted(await self._async_client.veo.generate(**request))

    async def aveo_get_task(self, task_id: str) -> dict[str, Any]:
        """Retrieve the original Veo task and return media URLs when it succeeds."""
        task_id = _required(task_id, "task_id")
        result = await self._async_client.tasks.get(task_id, service="veo")
        return _task_result(task_id, result)
