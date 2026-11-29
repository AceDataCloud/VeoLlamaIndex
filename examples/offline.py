"""Exercise an installed wheel with synthetic HTTP responses."""

import asyncio
import json
import socket
from importlib.metadata import version
from unittest.mock import patch

import httpx
import respx

from llama_index.tools.veo_acedatacloud import VeoToolSpec

BASE_URL = "https://api.acedata.cloud"
SUBMIT = "/veo/videos"
RETRIEVE = "/veo/tasks"
TASK = "offline-task-id"
URL = "https://example.test/clip.mp4"
PAYLOAD = {
    "data": [{"video_url": "https://example.test/clip.mp4", "state": "succeeded"}],
    "success": True,
    "task_id": "offline-task-id",
}
BODY = {
    "prompt": "Morning mist over a quiet lake",
    "model": "veo31-fast",
    "action": "text2video",
    "aspect_ratio": "16:9",
    "async": True,
}


async def main():
    with (
        patch.object(socket, "getaddrinfo", side_effect=AssertionError("DNS attempted")),
        patch.object(socket.socket, "connect", side_effect=AssertionError("Network attempted")),
        respx.mock(assert_all_mocked=True, assert_all_called=True) as mock,
    ):
        route = mock.post(BASE_URL + SUBMIT).mock(return_value=httpx.Response(202, json={"task_id": TASK}))
        poll = mock.post(BASE_URL + RETRIEVE).mock(
            side_effect=[
                httpx.Response(200, json={"id": TASK, "response": None}),
                httpx.Response(200, json={"id": TASK, "finished_at": 1, "response": PAYLOAD}),
            ]
        )
        spec = VeoToolSpec(api_token="fixture-application-key")
        try:
            tools = {tool.metadata.name: tool for tool in spec.to_tool_list()}
            assert list(tools) == ["veo_generate_video", "veo_get_task"]
            assert all("api_token" not in t.metadata.fn_schema.model_fields for t in tools.values())
            output = (
                tools["veo_generate_video"].call(prompt="Morning mist over a quiet lake", model="veo31-fast").raw_output
            )
            assert output == {"task_id": TASK, "status": "pending", "media_urls": []}
            assert tools["veo_get_task"].call(TASK).raw_output["status"] == "pending"
            finished = (await tools["veo_get_task"].acall(TASK)).raw_output
            assert finished == {"task_id": TASK, "status": "succeeded", "media_urls": [URL]}
            assert route.call_count == 1
            assert [json.loads(call.request.content) for call in poll.calls] == [
                {"action": "retrieve", "id": TASK},
                {"action": "retrieve", "id": TASK},
            ]
            assert json.loads(route.calls.last.request.content) == BODY
            assert route.calls.last.request.headers["Authorization"] == "Bearer fixture-application-key"
        finally:
            spec.close()
            await spec.aclose()
    print("Mocked native LlamaIndex tools passed on Core", version("llama-index-core"))


if __name__ == "__main__":
    asyncio.run(main())
