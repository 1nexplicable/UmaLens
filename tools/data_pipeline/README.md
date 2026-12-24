# Phase 1 Data Pipeline

Offline-first developer data pipeline for *Umamusume* CN (URA + UAF) sanitized numeric datasets.

## Scope & Compliance
- **Support cards**: **SSR only** (`rarity == 3`) by default (`--include-all-rarities` optional).
- **Zero copyrighted raw assets**: Raw `master.mdb`, `text_data.json`, BWIKI raw caches, and cloned third-party repos stay strictly inside `.gemini/` (gitignored).
- **Zero dialogue/story prose**: `data/` only stores pure numeric tables, IDs, minimal CN display names, and sanitized numeric event option deltas.

## Data Precedence
1. Local CN `master.mdb` extract (`.gemini/mdb_extracted/master_cn.json`) — **highest priority when present**
2. BWIKI CN structured Lua modules (`.gemini/bwiki_cache/modules/`)
3. `hzyhhzy/UmaAi` (`master` & `UAF` branches in `.gemini/umaai_master` / `.gemini/umaai_uaf`)

## Usage (PowerShell)

### 1. (Optional) Extract from local CN `master.mdb` (0 network requests)
Place your local CN `master.mdb` at `.gemini/master.mdb`, then run:
```powershell
python tools/data_pipeline/extract_master_mdb.py --mdb .gemini/master.mdb
```
Run built-in unit self-test:
```powershell
python tools/data_pipeline/extract_master_mdb.py --self-test
```

### 2. (Optional) Fetch/update BWIKI modules or `Category:事件` wikitext
Uses the official MediaWiki API (`titles=...`, ≤50 pages/request) with resumable caching under `.gemini/bwiki_cache/`:
```powershell
# Modules only (fast, ~15 pages)
python tools/data_pipeline/fetch_bwiki.py --modules-only

# Full Category:事件 wikitext (polite delay; stops cleanly if WAF/rate-limited)
python tools/data_pipeline/fetch_bwiki.py --events-only --delay 1.0
```

### 3. Build & Validate `data/`
```powershell
python tools/data_pipeline/build_phase1_data.py
python tools/data_pipeline/validate_data.py
```
