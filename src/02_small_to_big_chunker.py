"""
02. 结构感知切块 + 上下文路径头 (Contextual Chunk Headers) + 父子索引 (Small-to-Big)

核心解决三大问题：
1. 绝不拦腰切断 Markdown 表格（将整张表保留为原子块）；
2. 自动追踪 H1/H2/H3 标题层级，给每个子块注入 [文档名 > 章节路径] 上下文头，根治代词指代不明；
3. 生成小颗粒 Child Chunk（用于高精度检索）并关联完整 Parent Block（喂给 LLM 生成）。

运行方式：
    python3 src/02_small_to_big_chunker.py
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class ParentBlock:
    parent_id: str
    doc_id: str
    section_path: str
    text: str


@dataclass
class ChildChunk:
    chunk_hash: str
    parent_id: str
    doc_id: str
    section_path: str
    text: str
    embed_text: str  # 带 Contextual Chunk Header 的向量化文本
    is_table: bool = False
    metadata: Dict[str, object] = field(default_factory=dict)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def _split_atomic_blocks(section_body: str) -> List[Tuple[str, bool]]:
    """按空行切分段落，但保证连续的 Markdown 表格行永远作为一个原子块返回。"""
    lines = section_body.splitlines()
    blocks: List[Tuple[str, bool]] = []
    buf: List[str] = []
    in_table = False

    def flush() -> None:
        nonlocal buf, in_table
        text = "\n".join(buf).strip()
        if text:
            blocks.append((text, in_table))
        buf = []
        in_table = False

    for line in lines:
        stripped = line.strip()
        is_table_line = stripped.startswith("|") and stripped.endswith("|")
        if not stripped:
            flush()
            continue
        if is_table_line and not in_table:
            flush()
            in_table = True
            buf.append(line)
        elif not is_table_line and in_table:
            flush()
            buf.append(line)
        else:
            buf.append(line)
    flush()
    return blocks


def structure_aware_parent_child_chunk(
    doc_id: str,
    doc_title: str,
    markdown_text: str,
    child_max_chars: int = 120,
    child_overlap: int = 25,
) -> Tuple[Dict[str, ParentBlock], List[ChildChunk]]:
    """解析 Markdown 标题树并构建父子索引结构。"""
    heading_stack: List[Tuple[int, str]] = []
    sections: List[Tuple[str, str]] = []
    current_lines: List[str] = []
    current_path = doc_title

    def commit_section() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_path, body))

    for line in markdown_text.splitlines():
        m = re.match(r"^(#{1,4})\s+(.+)$", line.strip())
        if m:
            commit_section()
            current_lines = []
            level = len(m.group(1))
            title = m.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_path = " > ".join([doc_title] + [t for _, t in heading_stack])
        else:
            current_lines.append(line)
    commit_section()

    parents: Dict[str, ParentBlock] = {}
    children: List[ChildChunk] = []

    for sec_idx, (sec_path, body) in enumerate(sections):
        parent_id = f"{doc_id}#p{sec_idx}"
        parents[parent_id] = ParentBlock(
            parent_id=parent_id, doc_id=doc_id, section_path=sec_path, text=body
        )

        atomic_blocks = _split_atomic_blocks(body)
        for block_text, is_table in atomic_blocks:
            if is_table or len(block_text) <= child_max_chars:
                sub_texts = [block_text]
            else:
                sub_texts = []
                start = 0
                step = max(1, child_max_chars - child_overlap)
                while start < len(block_text):
                    sub_texts.append(block_text[start : start + child_max_chars])
                    if start + child_max_chars >= len(block_text):
                        break
                    start += step

            for sub in sub_texts:
                embed_text = f"[{sec_path}]\n{sub}"
                children.append(
                    ChildChunk(
                        chunk_hash=_sha256(embed_text),
                        parent_id=parent_id,
                        doc_id=doc_id,
                        section_path=sec_path,
                        text=sub,
                        embed_text=embed_text,
                        is_table=is_table,
                        metadata={"section_path": sec_path, "is_table": is_table},
                    )
                )

    return parents, children


SAMPLE_POLICY_MD = """# 2026 年度员工差旅管理制度

## 第一章 住宿费核销标准

### 一线城市标准
员工因公前往北京、上海、广州、深圳出差，住宿费用上限为 600 元/晚。如遇大型展会或旅游旺季导致酒店价格上涨，上述标准可申请上浮 20%，但需提前在 OA 系统提交部门总监特批。

| 城市级别 | 代表城市 | 常规上限（元/晚） | 旺季特批上限（元/晚） |
| :--- | :--- | :--- | :--- |
| 一线城市 | 北上广深 | 600 | 720 |
| 新一线城市 | 杭州、成都、南京 | 450 | 540 |
| 其他城市 | 其余地级市 | 350 | 420 |

## 第二章 餐饮与交通补贴
出差期间每日固定餐补为 100 元/天，无需提供餐饮发票，随差旅报销单自动发放。市内交通优先使用企业聚合打车账号，实报实销。
"""


if __name__ == "__main__":
    parent_store, child_chunks = structure_aware_parent_child_chunk(
        doc_id="hr_travel_2026",
        doc_title="2026差旅制度",
        markdown_text=SAMPLE_POLICY_MD,
        child_max_chars=95,
        child_overlap=20,
    )
    print(f"生成 Parent 父块数: {len(parent_store)} | Child 子块数: {len(child_chunks)}\n")
    for i, c in enumerate(child_chunks, 1):
        tag = "[TABLE-ATOMIC]" if c.is_table else "[TEXT-CHILD]"
        print(f"Child #{i} {tag} -> parent={c.parent_id}")
        print(f"  带上下文头的检索文本:\n    {c.embed_text.replace(chr(10), chr(10) + '    ')}\n")
