#!/usr/bin/env python3
"""
Lightweight stdlib-only parser for BWIKI MediaWiki Lua data modules
(`p.<table> = { {k="v", ...}, ... }`).
"""

import pathlib
import re
from typing import Dict, List

_KV_PAT = re.compile(r'([A-Za-z0-9_]+)="((?:\\.|[^"])*)"')


def _unescape_lua_str(val: str) -> str:
    return (
        val.replace('\\"', '"')
        .replace("\\n", "\n")
        .replace("\\r", "")
        .replace("\\\\", "\\")
    )


def parse_lua_table(text: str, table_name: str) -> List[Dict[str, str]]:
    """Extract all single-line record dicts `{k="v",...}` inside `p.<table_name> = { ... }`."""
    m = re.search(rf"^p\.{re.escape(table_name)}\s*=\s*\{{(.*?)^\}}", text, re.M | re.S)
    if not m:
        return []
    body = m.group(1)
    rows: List[Dict[str, str]] = []
    for line in body.splitlines():
        s = line.strip()
        if not s.startswith("{"):
            continue
        pairs = _KV_PAT.findall(s)
        if pairs:
            rows.append({k: _unescape_lua_str(v) for k, v in pairs})
    return rows


def load_lua_table(lua_path: pathlib.Path, table_name: str) -> List[Dict[str, str]]:
    if not lua_path.exists():
        return []
    return parse_lua_table(lua_path.read_text(encoding="utf-8"), table_name)
