#!/usr/bin/env python3
"""
Polite MediaWiki API fetcher for Umamusume BWIKI (`https://wiki.biligame.com/umamusume/api.php`).

Follows official MediaWiki API:Etiquette guidelines to avoid overloading the server:
  1. Single persistent HTTPS connection (HTTP Keep-Alive, strictly serial, concurrency=1).
  2. Standard `Accept-Encoding: gzip` compression (~80-85% bandwidth reduction).
  3. Official MediaWiki `maxlag=5` parameter to yield automatically when server DB is busy.
  4. Read-only `GET` using `generator=categorymembers` (`gcmlimit=20`, ~3 KB gzipped/request),
     avoiding `POST /api.php` and large `cmlimit=500` bursts.
  5. Resumable cursor (`gcmcontinue`) checkpointed after every batch under `.gemini/bwiki_cache/`.
  6. Gentle default request interval (`--delay 3.0` seconds) and immediate clean exit
     (zero retries / zero circumvention) if the server returns HTTP 403 / 429 / 567.
"""

import argparse
import gzip
import http.client
import json
import pathlib
import random
import sys
import time
import urllib.parse
from typing import Dict, List, Optional

API_HOST = "wiki.biligame.com"
API_PATH = "/umamusume/api.php"
USER_AGENT = "UmaAiAssistantDataPipeline/1.0 (offline personal research; MediaWiki API etiquette; gzip; keep-alive)"

DEFAULT_MODULES = [
    "模块:简中支援卡效果数据库内容",
    "模块:简中数据库内容",
    "模块:简中剧本数据库内容",
    "模块:简中比赛数据库内容",
    "模块:技能简中数据库内容",
    "模块:事件简中数据库内容",
    "模块:事件数据库",
    "模块:事件数据库2",
    "模块:通用事件数据库",
    "模块:UAF基础能力提升",
    "模块:文本数据库内容",
    "模块:简中数据库",
    "模块:数据库",
    "模块:数据库内容",
    "模块:日服剧本数据库内容",
]


class PoliteMediaWikiClient:
    """Serial Keep-Alive + Gzip MediaWiki API client following official API:Etiquette."""

    def __init__(self, timeout: int = 30) -> None:
        self.timeout = timeout
        self._conn: Optional[http.client.HTTPSConnection] = None

    def _get_conn(self) -> http.client.HTTPSConnection:
        if self._conn is None:
            self._conn = http.client.HTTPSConnection(API_HOST, timeout=self.timeout)
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None

    def get_json(self, params: Dict[str, str], maxlag: int = 5) -> dict:
        q = dict(params)
        q["format"] = "json"
        q["formatversion"] = "2"
        q["maxlag"] = str(maxlag)
        url_path = f"{API_PATH}?{urllib.parse.urlencode(q)}"
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "Connection": "keep-alive",
        }

        for attempt in range(2):
            conn = self._get_conn()
            try:
                conn.request("GET", url_path, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
            except (http.client.HTTPException, OSError) as exc:
                # Persistent socket closed by idle timeout -> reconnect once
                self.close()
                if attempt == 0:
                    continue
                raise RuntimeError(f"Network error contacting BWIKI API: {exc}") from exc

            if resp.status in (403, 429, 567):
                self.close()
                raise RuntimeError(
                    f"BWIKI returned HTTP {resp.status} (rate-limit / WAF gate). "
                    "Stopped immediately without retrying; resume later when cooldown expires."
                )
            if resp.status != 200:
                self.close()
                raise RuntimeError(f"Unexpected HTTP status {resp.status} from BWIKI API.")

            if resp.getheader("Content-Encoding", "").lower() == "gzip":
                raw = gzip.decompress(raw)

            data = json.loads(raw.decode("utf-8"))
            # Official MediaWiki maxlag polite backoff
            if "error" in data and data["error"].get("code") == "maxlag":
                retry_after = float(resp.getheader("Retry-After", "5") or 5.0)
                print(f"[maxlag] Server busy, sleeping {retry_after:.1f}s per Retry-After...", file=sys.stderr)
                time.sleep(max(retry_after, 5.0))
                continue
            return data

        raise RuntimeError("MediaWiki API maxlag persisted.")


def polite_sleep(base_delay: float) -> None:
    jitter = random.uniform(0.0, max(0.3, base_delay * 0.25))
    time.sleep(base_delay + jitter)


def fetch_modules(
    client: PoliteMediaWikiClient,
    cache_dir: pathlib.Path,
    modules: List[str],
    force: bool = False,
    delay: float = 2.5,
) -> None:
    mod_dir = cache_dir / "modules"
    mod_dir.mkdir(parents=True, exist_ok=True)
    meta_path = mod_dir / "_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    to_fetch = []
    for m in modules:
        safe = m.replace(":", "_").replace("/", "_")
        if force or not (mod_dir / f"{safe}.lua").exists():
            to_fetch.append(m)

    if not to_fetch:
        print(f"[modules] All {len(modules)} modules already cached in {mod_dir} (0 requests needed).")
        return

    print(f"[modules] Fetching {len(to_fetch)} missing modules one by one (gzip + keep-alive)...")
    for idx, title in enumerate(to_fetch):
        res = client.get_json(
            {
                "action": "query",
                "prop": "revisions",
                "rvprop": "content|timestamp",
                "rvslots": "main",
                "titles": title,
            }
        )
        for p in res.get("query", {}).get("pages", []):
            if p.get("missing") or not p.get("revisions"):
                continue
            rev = p["revisions"][0]
            content = rev.get("slots", {}).get("main", {}).get("content", "")
            safe = p["title"].replace(":", "_").replace("/", "_")
            target = mod_dir / f"{safe}.lua"
            target.write_text(content, encoding="utf-8")
            meta[p["title"]] = {
                "file": target.name,
                "pageid": p.get("pageid"),
                "timestamp": rev.get("timestamp", ""),
                "bytes": len(content.encode("utf-8")),
            }
            print(f"  [{idx + 1}/{len(to_fetch)}] saved {p['title']} ({meta[p['title']]['bytes']:,} bytes)")
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        if idx + 1 < len(to_fetch):
            polite_sleep(delay)


def fetch_events_via_generator(
    client: PoliteMediaWikiClient,
    cache_dir: pathlib.Path,
    batch_size: int = 20,
    delay: float = 3.0,
    max_batches: Optional[int] = None,
    reset_cursor: bool = False,
) -> None:
    """
    Use `generator=categorymembers` via read-only GET to stream `Category:事件` pages
    in small gzipped batches (~3 KB/request), checkpointing `gcmcontinue` after each batch.
    """
    assert 1 <= batch_size <= 50, "batch_size must be between 1 and 50"
    ev_dir = cache_dir / "events"
    ev_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = ev_dir / "pages.jsonl"
    state_path = ev_dir / "cursor_state.json"

    seen_titles = set()
    if jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    seen_titles.add(json.loads(line)["title"])
                except (KeyError, json.JSONDecodeError):
                    continue

    state = {"gcmcontinue": None, "completed": False}
    if state_path.exists() and not reset_cursor:
        state = json.loads(state_path.read_text(encoding="utf-8"))

    if state.get("completed") and not reset_cursor:
        print(f"[events] Crawl already marked completed ({len(seen_titles)} pages cached in {jsonl_path}).")
        return

    gcmcontinue: Optional[str] = state.get("gcmcontinue")
    print(
        f"[events] Starting gentle generator fetch (batch_size={batch_size}, delay~{delay:.1f}s, "
        f"already_cached={len(seen_titles)}, resume_cursor={'yes' if gcmcontinue else 'start'})..."
    )

    batches_done = 0
    t0 = time.time()
    with jsonl_path.open("a", encoding="utf-8") as fh:
        while True:
            if max_batches is not None and batches_done >= max_batches:
                print(f"[events] Reached --max-batches={max_batches}; cursor saved cleanly for next run.")
                break

            params = {
                "action": "query",
                "generator": "categorymembers",
                "gcmtitle": "Category:事件",
                "gcmnamespace": "0",
                "gcmlimit": str(batch_size),
                "prop": "revisions",
                "rvprop": "content|timestamp",
                "rvslots": "main",
            }
            if gcmcontinue:
                params["gcmcontinue"] = gcmcontinue

            res = client.get_json(params)
            pages = res.get("query", {}).get("pages", [])
            new_in_batch = 0
            for p in pages:
                if p.get("missing") or not p.get("revisions"):
                    continue
                title = p["title"]
                if title in seen_titles:
                    continue
                rev = p["revisions"][0]
                content = rev.get("slots", {}).get("main", {}).get("content", "")
                rec = {
                    "pageid": p.get("pageid"),
                    "title": title,
                    "timestamp": rev.get("timestamp", ""),
                    "content": content,
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                seen_titles.add(title)
                new_in_batch += 1
            fh.flush()

            batches_done += 1
            next_cont = res.get("continue", {}).get("gcmcontinue")
            if next_cont:
                gcmcontinue = next_cont
                state_path.write_text(
                    json.dumps({"gcmcontinue": gcmcontinue, "completed": False, "cached_count": len(seen_titles)}, indent=2),
                    encoding="utf-8",
                )
            else:
                state_path.write_text(
                    json.dumps({"gcmcontinue": None, "completed": True, "cached_count": len(seen_titles)}, indent=2),
                    encoding="utf-8",
                )
                elapsed = time.time() - t0
                print(f"[events] Completed! Total cached pages: {len(seen_titles)} ({elapsed:.1f}s).")
                break

            if batches_done % 10 == 0:
                elapsed = time.time() - t0
                print(
                    f"  [events] batches={batches_done}, newly_added_last={new_in_batch}, "
                    f"total_cached={len(seen_titles)}, elapsed={elapsed:.1f}s"
                )
            polite_sleep(delay)


def main() -> None:
    parser = argparse.ArgumentParser(description="Polite MediaWiki API fetcher for BWIKI Umamusume data.")
    parser.add_argument("--cache-dir", type=pathlib.Path, default=pathlib.Path(".gemini/bwiki_cache"))
    parser.add_argument("--modules-only", action="store_true", help="Only fetch missing Lua database modules.")
    parser.add_argument("--events-only", action="store_true", help="Only fetch Category:事件 pages.")
    parser.add_argument("--force-modules", action="store_true", help="Re-download Lua modules even if cached.")
    parser.add_argument("--batch-size", type=int, default=20, help="Pages per generator GET request (1..50, default 20).")
    parser.add_argument("--delay", type=float, default=3.0, help="Base delay in seconds between requests (default 3.0).")
    parser.add_argument("--max-batches", type=int, default=None, help="Optional max batches per session (resumable).")
    parser.add_argument("--reset-cursor", action="store_true", help="Restart Category:事件 cursor from beginning.")
    args = parser.parse_args()

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    client = PoliteMediaWikiClient()
    try:
        if not args.events_only:
            fetch_modules(client, args.cache_dir, DEFAULT_MODULES, force=args.force_modules, delay=args.delay)
        if not args.modules_only:
            fetch_events_via_generator(
                client,
                args.cache_dir,
                batch_size=args.batch_size,
                delay=args.delay,
                max_batches=args.max_batches,
                reset_cursor=args.reset_cursor,
            )
    finally:
        client.close()


if __name__ == "__main__":
    main()
