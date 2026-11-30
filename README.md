# Veo for LlamaIndex

Generate video from a text prompt, one or two ordered frames, or reference ingredients. [简体中文](readme/README_zh_Hans.md)

Install this package from the checked-out source with `python -m pip install .`.
The [releases page](https://github.com/AceDataCloud/VeoLlamaIndex/releases) hosts built distributions when available.

Copy your application API key from the [Applications console](https://platform.acedata.cloud/console/applications).
Set `ACEDATACLOUD_API_TOKEN` and allow /veo/videos and /veo/tasks if the key restricts **Allowed APIs**.

```python
from llama_index.tools.veo_acedatacloud import VeoToolSpec

spec = VeoToolSpec()
tools = {tool.metadata.name: tool for tool in spec.to_tool_list()}
result = tools["veo_generate_video"].call(prompt="Morning mist over a quiet lake", model="veo31-fast")
print(result.raw_output)
spec.close()
```

The request can consume credits. Save the returned `task_id` and call `veo_get_task` with that ID. Read URLs after the task succeeds. Check application history if the submission outcome is uncertain.
The corresponding `acall` methods support async LlamaIndex agents. Close the async client with `await spec.aclose()`.

[API guide](https://docs.acedata.cloud/en/guides/veo/veo_videos) · [Offline consumer example](examples/offline.py)
