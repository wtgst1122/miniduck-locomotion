#!/usr/bin/env python3
"""校验仓库内 Markdown 的相对链接与标题锚点是否有效。

用法：
    python tools/check_links.py

退出码：0 = 全部有效，1 = 存在失效链接。
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def slug(text: str) -> str:
    """近似 GitHub 的标题锚点规则。

    小写 → 去掉反引号与星号 → 去掉标点（保留字母数字下划线连字符与中文）
    → 空格转连字符。
    """
    text = text.strip().lower()
    text = re.sub(r"[`*]", "", text)
    text = re.sub(r"[^\w\s\-\u4e00-\u9fff]", "", text)
    return text.replace(" ", "-")


def collect_anchors():
    anchors = {}
    for dirpath, _, filenames in os.walk(ROOT):
        if ".git" in dirpath.split(os.sep):
            continue
        for name in filenames:
            if not name.endswith(".md"):
                continue
            path = os.path.join(dirpath, name)
            text = open(path, encoding="utf-8").read()
            rel = os.path.relpath(path, ROOT).replace("\\", "/")
            anchors[rel] = {
                slug(m.group(2))
                for m in re.finditer(r"^(#{1,6})\s+(.*)$", text, re.M)
            }
    return anchors


def check():
    anchors = collect_anchors()
    problems = []

    for dirpath, _, filenames in os.walk(ROOT):
        if ".git" in dirpath.split(os.sep):
            continue
        for name in filenames:
            if not name.endswith(".md"):
                continue
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, ROOT).replace("\\", "/")
            text = open(path, encoding="utf-8").read()

            for match in re.finditer(r"\]\(([^)]+)\)", text):
                target = match.group(1).strip()
                if target.startswith(("http://", "https://", "mailto:")):
                    continue

                file_part, _, anchor = target.partition("#")

                if file_part:
                    abs_target = os.path.normpath(
                        os.path.join(dirpath, file_part)
                    )
                    if not os.path.exists(abs_target):
                        problems.append((rel, "文件不存在", target))
                        continue
                    key = os.path.relpath(abs_target, ROOT).replace("\\", "/")
                else:
                    key = rel

                if anchor and key in anchors and anchor not in anchors[key]:
                    problems.append((rel, "锚点不存在", target))

    return problems


def main() -> int:
    problems = check()
    if not problems:
        print("OK: 所有相对链接与锚点有效")
        return 0

    print(f"发现 {len(problems)} 处问题：")
    for rel, kind, target in problems:
        print(f"  {rel}  [{kind}]  {target}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
