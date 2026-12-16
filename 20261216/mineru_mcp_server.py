from __future__ import annotations

import os

from mcp.server.fastmcp import FastMCP
from mineru.parser import MinerUApiParser
from mineru.parser.writer import FileBasedDataWriter

# MinerU 解析服务地址（即 mineru-api 的监听地址）
MINERU_API_URL = os.environ.get("MINERU_API_URL", "http://127.0.0.1:8000")
# 本 MCP 服务（SSE）监听地址/端口，避开 8000 以免与 mineru-api 冲突
MCP_HOST = os.environ.get("MINERU_MCP_HOST", "0.0.0.0")
MCP_PORT = int(os.environ.get("MINERU_MCP_PORT", "8001"))

mcp = FastMCP(name="mineru", host=MCP_HOST, port=MCP_PORT)


@mcp.tool()
async def parse_document(
    file_path: str,
    page_range: str = "1-20",
    tier: str = "standard",
    output_md: str = "./output/test.md",
    include_images: bool = True,
    max_chars: int = 0,
) -> str:
    """把 minerU/test2.py 的解析逻辑封装为 MCP 工具：解析文档并返回 Markdown。

    Args:
        file_path: 待解析文件的绝对路径。
        page_range: PDF 页码范围，1 基，如 "1-5"、"1-20"、"all"；空串表示全部。
        tier: 解析档位，可选 standard / basic / flash / advanced。
        output_md: 结果保存目录（对应原脚本的 FileBasedDataWriter 目标）；空串表示不保存。
        include_images: 是否包含图片（对应 include_images=True）。
        max_chars: 返回文本的最大字符数，0 表示不限制。
    """
    parser = MinerUApiParser(
        api_url=MINERU_API_URL,
        tier=tier,
        include_images=include_images,
    )
    # 与原脚本一致：带进度回调 + 取消联动
    result = await parser.parse_async(
        file_path,
        page_range=page_range,
        status_callback=lambda status: print(f"status: {status}", flush=True),
        cancel_on_cancel=True,
    )

    markdown = result.markdown()
    if output_md:
        result.save(FileBasedDataWriter(output_md))

    if max_chars and len(markdown) > max_chars:
        return markdown[:max_chars] + f"\n\n...[已截断，全文共 {len(markdown)} 字符]"
    return markdown


if __name__ == "__main__":
    mcp.run(transport="sse")
