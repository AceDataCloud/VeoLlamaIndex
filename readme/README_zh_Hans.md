# LlamaIndex Veo 工具

支持根据提示词、首帧或首尾帧以及参考图素材生成视频。 [English](../README.md)

从源码目录运行 `python -m pip install .`。在[应用控制台](https://platform.acedata.cloud/console/applications)复制应用 API Key 并设置 `ACEDATACLOUD_API_TOKEN`。
如 API Key 限制调用范围，请勾选 /veo/videos and /veo/tasks。

通过 `from llama_index.tools.veo_acedatacloud import VeoToolSpec` 导入。
实例化后调用 `to_tool_list()` 注册到 LlamaIndex，再使用 `veo_generate_video`。
调用可能消耗积分。运行示例见[英文说明](../README.md)和[离线脚本](../examples/offline.py)。
