"""Formation ("编成信息") screen parser, self-learning card thumbnail matcher, and hybrid detail scanner.

Workflow:
1. Single-frame parse on the "编成信息" modal reads:
   - Trained Uma name & ID (OCR + ``UmaIndex``) and star count (1..5★).
   - All 6 support cards' type badge (速/耐/力/根/智/友/团), borrowed-friend flag,
     and limit break (0..4破 via 4 cyan diamonds + ``等级XX`` OCR cross-check).
   - Clean inner artwork crop (``64x48``) for each of the 6 cards, matched against
     local self-learned fingerprints in ``user_data/card_thumbs/``.
2. Hybrid detail scan (for any card not yet found in ``user_data/card_thumbs/``):
   - Performs read-only tap (with long-press fallback) on the unmatched card slot to
     open the "协助卡详情" modal, OCRs its full CN name, matches ``SupportCardCatalog``,
     permanently registers the artwork fingerprint into ``user_data/card_thumbs/``,
     and taps "关闭" to return to "编成信息".
   - Subsequent scans recognize all cached cards in 0 clicks (< 0.2s).
3. User corrections in the Deck UI automatically update ``user_data/card_thumbs/``
   when applied, improving accuracy over time with zero copyrighted assets in git.
"""

from __future__ import annotations

import json
import re
import threading
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from client.core.presets import SupportCardCatalog
from client.device.capture import normalize_to_canvas
from client.paths import get_card_thumbs_dir
from client.vision.core.portrait_embed import PortraitEmbedder

from .common_parser import UmaIndex, load_layout
from .ocr import OcrEngine

CARD_TYPE_KEY_TO_ID: dict[str, int] = {
    "speed": 0,
    "stamina": 1,
    "power": 2,
    "guts": 3,
    "wit": 4,
    "friend": 5,
    "group": 6,
}

CARD_TYPE_ID_TO_KEY: dict[int, str] = {v: k for k, v in CARD_TYPE_KEY_TO_ID.items()}

CARD_TYPE_ID_TO_CN: dict[int, str] = {
    0: "速",
    1: "耐",
    2: "力",
    3: "根",
    4: "智",
    5: "友",
    6: "团",
}

THUMB_SIZE: tuple[int, int] = (64, 48)  # (width, height)


def _crop_box(image: Image.Image, box: list[int] | tuple[int, int, int, int]) -> Image.Image:
    x0, y0, x1, y1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    return image.crop((max(0, x0), max(0, y0), min(image.width, x1), min(image.height, y1)))


def _norm_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text)
    s = s.replace("【", "[").replace("】", "]").replace("［", "[").replace("］", "]")
    return re.sub(r"\s+", "", s).strip()


def _resolve_formation_cfg(layout: dict[str, Any] | None = None) -> dict[str, Any]:
    if isinstance(layout, dict) and isinstance(layout.get("formation"), dict):
        return layout["formation"]
    common = load_layout("720x1280_common.json")
    return common["formation"]


def classify_formation_card_badge(badge_rgb: np.ndarray) -> str:
    """Classify the top-right type icon on a formation support card thumbnail."""
    if badge_rgb.size == 0:
        return "speed"
    hsv = cv2.cvtColor(badge_rgb, cv2.COLOR_RGB2HSV)
    sat_mask = (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 95)
    if int(sat_mask.sum()) < 20:
        return "friend"

    sat_hsv = hsv[sat_mask]
    sat_rgb = badge_rgb[sat_mask]
    med_h = float(np.median(sat_hsv[:, 0]))
    mean_r, mean_g, mean_b = sat_rgb.mean(axis=0)

    # Pink/magenta flame (Guts): H ~ 142..177 with B noticeably above G
    if 138 <= med_h <= 179 and mean_b > mean_g + 10:
        return "guts"
    # Warm red heart (Stamina)
    if med_h <= 11 or (med_h >= 170 and mean_r > mean_b + 30):
        return "stamina"
    # Orange-amber fist (Power) vs golden-yellow person (Friend)
    if 12 <= med_h <= 20:
        return "power"
    if 21 <= med_h <= 35:
        return "friend"
    # Yellow-green (Group) vs teal-green grad cap (Wit)
    if 36 <= med_h <= 62:
        return "group"
    if 63 <= med_h <= 88:
        return "wit"
    # Sky blue shoe (Speed)
    if 89 <= med_h <= 130:
        return "speed"
    return "friend"


class CardThumbMatcher:
    """Self-learning local support card artwork matcher stored under ``user_data/card_thumbs/``."""

    MAX_VARIANTS_PER_CARD = 3
    EMBEDDINGS_FILENAME = "embeddings.npz"

    def __init__(
        self,
        cache_dir: Path | None = None,
        enabled: bool = True,
        *,
        embedder: PortraitEmbedder | None = None,
        use_embedder: bool = True,
    ):
        self.cache_dir = cache_dir if cache_dir is not None else get_card_thumbs_dir()
        self.enabled = bool(enabled)
        self.use_embedder = bool(use_embedder)
        self._embedder: PortraitEmbedder | None = embedder
        self._embedder_initialized = embedder is not None
        self._index: dict[str, dict[str, Any]] = {}
        self._features: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._embeddings: dict[str, np.ndarray] = {}
        self._loaded = False

    def _get_embedder(self) -> PortraitEmbedder | None:
        if not self.use_embedder:
            return None
        if not self._embedder_initialized:
            self._embedder_initialized = True
            self._embedder = PortraitEmbedder()
        if self._embedder is not None and self._embedder.available:
            return self._embedder
        return None

    def _embeddings_path(self) -> Path:
        return self.cache_dir / self.EMBEDDINGS_FILENAME

    def _save_embeddings(self) -> None:
        if not self._embeddings:
            return
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez(self._embeddings_path(), **self._embeddings)
        except OSError:
            pass

    def _load_cached_embeddings(self, embedder: PortraitEmbedder, crops: dict[str, np.ndarray]) -> None:
        emb_path = self._embeddings_path()
        if emb_path.is_file():
            try:
                with np.load(emb_path, allow_pickle=False) as data:
                    for key in data.files:
                        if key in self._index:
                            vec = np.asarray(data[key], dtype=np.float32).reshape(-1)
                            if vec.size > 0 and (embedder.embed_dim is None or vec.size == embedder.embed_dim):
                                self._embeddings[key] = vec
            except Exception:
                self._embeddings.clear()

        missing_keys = [k for k in crops if k not in self._embeddings]
        if missing_keys:
            vecs = embedder.try_embed_batch([crops[k] for k in missing_keys])
            if vecs is not None and vecs.shape[0] == len(missing_keys):
                for idx, key in enumerate(missing_keys):
                    self._embeddings[key] = vecs[idx]
                self._save_embeddings()

    def _ensure_loaded(self) -> None:
        if self._loaded or not self.enabled:
            self._loaded = True
            return
        self._loaded = True
        idx_path = self.cache_dir / "index.json"
        if not idx_path.is_file():
            return
        try:
            raw = json.loads(idx_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return
        self._index = raw
        crops: dict[str, np.ndarray] = {}
        for key, meta in list(self._index.items()):
            if not isinstance(meta, dict):
                continue
            fpath = self.cache_dir / str(meta.get("file", f"{key}.png"))
            if not fpath.is_file():
                continue
            try:
                arr = np.asarray(Image.open(fpath).convert("RGB"), dtype=np.uint8)
                crops[key] = arr
                self._features[key] = self._compute_features(arr)
            except Exception:
                continue
        embedder = self._get_embedder()
        if embedder is not None and crops:
            self._load_cached_embeddings(embedder, crops)

    @staticmethod
    def normalize_crop(crop_rgb: np.ndarray) -> np.ndarray:
        if crop_rgb.size == 0:
            return np.zeros((THUMB_SIZE[1], THUMB_SIZE[0], 3), dtype=np.uint8)
        if crop_rgb.shape[1] == THUMB_SIZE[0] and crop_rgb.shape[0] == THUMB_SIZE[1]:
            return crop_rgb.copy()
        return cv2.resize(crop_rgb, THUMB_SIZE, interpolation=cv2.INTER_AREA)

    @staticmethod
    def _compute_features(crop_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        norm_img = CardThumbMatcher.normalize_crop(crop_rgb)
        # 1) Spatial RGB descriptor (24x18x3)
        rgb_small = cv2.resize(norm_img, (24, 18), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        rgb_small -= float(rgb_small.mean())
        rgb_norm = float(np.linalg.norm(rgb_small))
        if rgb_norm > 1e-6:
            rgb_small /= rgb_norm

        # 2) Sobel gradient magnitude descriptor (24x18)
        gray = cv2.cvtColor(norm_img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gmag = cv2.resize(np.sqrt(gx * gx + gy * gy), (24, 18), interpolation=cv2.INTER_AREA).ravel()
        g_norm = float(np.linalg.norm(gmag))
        if g_norm > 1e-6:
            gmag /= g_norm

        # 3) HSV 2D color histogram (18x8)
        hsv = cv2.cvtColor(norm_img, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]).astype(np.float32).ravel()
        h_norm = float(np.linalg.norm(hist))
        if h_norm > 1e-6:
            hist /= h_norm

        return (rgb_small, gmag, hist)

    def match(
        self,
        crop_rgb: np.ndarray,
        expected_card_type_id: int | None = None,
        min_score: float = 0.86,
    ) -> tuple[int | None, float]:
        """Match a card artwork crop against cached thumbnails, returning ``(card_id, score)``."""
        if not self.enabled or crop_rgb.size == 0:
            return (None, 0.0)
        self._ensure_loaded()
        if not self._features:
            return (None, 0.0)

        norm_img = self.normalize_crop(crop_rgb)
        q_rgb, q_grad, q_hist = self._compute_features(norm_img)
        embedder = self._get_embedder()
        q_emb = embedder.embed_one(norm_img) if (embedder is not None and self._embeddings) else None
        best_cid: int | None = None
        best_raw = 0.0
        best_eff = 0.0

        for key, (t_rgb, t_grad, t_hist) in self._features.items():
            meta = self._index.get(key) or {}
            cid = meta.get("card_id")
            if cid is None:
                continue
            sim_rgb = max(0.0, float(np.dot(q_rgb, t_rgb)))
            sim_grad = max(0.0, float(np.dot(q_grad, t_grad)))
            sim_hist = max(0.0, float(np.dot(q_hist, t_hist)))
            legacy_raw = 0.50 * sim_rgb + 0.25 * sim_grad + 0.25 * sim_hist
            t_emb = self._embeddings.get(key)
            if q_emb is not None and t_emb is not None and t_emb.shape == q_emb.shape:
                emb_raw = max(0.0, float(np.dot(q_emb, t_emb)))
                # Fuse semantic embedding with spatial RGB+Sobel+HSV so degenerate textures
                # (e.g. blank/noise crops) cannot collide falsely on embeddings alone.
                raw = 0.60 * emb_raw + 0.40 * legacy_raw
            else:
                raw = legacy_raw
            eff = raw
            c_type = meta.get("card_type")
            if expected_card_type_id is not None and c_type is not None:
                if int(c_type) == int(expected_card_type_id):
                    eff += 0.03
                elif {int(c_type), int(expected_card_type_id)} != {2, 5}:
                    # Non-matching type (other than close power/friend yellow) gets a slight penalty
                    eff -= 0.05
            if eff > best_eff:
                best_eff = eff
                best_raw = raw
                best_cid = int(cid)

        if best_cid is not None and best_raw >= min_score:
            return (best_cid, round(min(1.0, best_raw), 4))
        return (None, round(best_raw, 4))

    def register(
        self,
        card_id: int,
        crop_rgb: np.ndarray,
        card_type_id: int | None = None,
        cn_name: str = "",
    ) -> str | None:
        """Save or update a support card artwork fingerprint under ``user_data/card_thumbs/``."""
        if not self.enabled or crop_rgb.size == 0 or int(card_id) <= 0:
            return None
        self._ensure_loaded()
        cid = int(card_id)
        norm_img = self.normalize_crop(crop_rgb)
        q_rgb, q_grad, q_hist = self._compute_features(norm_img)
        embedder = self._get_embedder()
        q_emb = embedder.embed_one(norm_img) if embedder is not None else None

        # If a very close entry already exists under a DIFFERENT card_id, remove that stale mislabel.
        stale_keys: list[str] = []
        same_card_keys: list[str] = []
        near_dup_same_card = False
        for key, (t_rgb, t_grad, t_hist) in list(self._features.items()):
            meta = self._index.get(key) or {}
            legacy_sim = (
                0.50 * max(0.0, float(np.dot(q_rgb, t_rgb)))
                + 0.25 * max(0.0, float(np.dot(q_grad, t_grad)))
                + 0.25 * max(0.0, float(np.dot(q_hist, t_hist)))
            )
            t_emb = self._embeddings.get(key)
            if q_emb is not None and t_emb is not None and t_emb.shape == q_emb.shape:
                emb_sim = max(0.0, float(np.dot(q_emb, t_emb)))
                sim = 0.60 * emb_sim + 0.40 * legacy_sim
            else:
                sim = legacy_sim
            existing_cid = meta.get("card_id")
            if existing_cid is not None and int(existing_cid) == cid:
                same_card_keys.append(key)
                if sim >= 0.96:
                    near_dup_same_card = True
            elif sim >= 0.94:
                stale_keys.append(key)

        for sk in stale_keys:
            old_meta = self._index.pop(sk, None)
            self._features.pop(sk, None)
            self._embeddings.pop(sk, None)
            if isinstance(old_meta, dict) and old_meta.get("file"):
                try:
                    (self.cache_dir / str(old_meta["file"])).unlink(missing_ok=True)
                except OSError:
                    pass

        if near_dup_same_card and not stale_keys:
            if q_emb is not None and same_card_keys[0] not in self._embeddings:
                self._embeddings[same_card_keys[0]] = q_emb
                self._save_embeddings()
            return same_card_keys[0]

        if len(same_card_keys) < self.MAX_VARIANTS_PER_CARD:
            slot_idx = 0
            while True:
                entry_key = f"{cid}" if slot_idx == 0 else f"{cid}_{slot_idx}"
                if entry_key not in self._index:
                    break
                slot_idx += 1
        else:
            entry_key = same_card_keys[-1]

        filename = f"{entry_key}.png"
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(norm_img).save(self.cache_dir / filename)
            self._index[entry_key] = {
                "card_id": cid,
                "file": filename,
                "card_type": int(card_type_id) if card_type_id is not None else None,
                "cn_name": str(cn_name or ""),
            }
            self._features[entry_key] = (q_rgb, q_grad, q_hist)
            if q_emb is not None:
                self._embeddings[entry_key] = q_emb
                self._save_embeddings()
            (self.cache_dir / "index.json").write_text(
                json.dumps(self._index, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return entry_key
        except OSError:
            return None


@dataclass
class FormationCardSlot:
    slot_index: int
    card_type_key: str
    card_type_id: int
    lb: int
    lb_diamonds: int
    level: int | None
    is_friend_borrow: bool
    matched_card_id: int | None = None
    matched_card_name: str = ""
    match_score: float = 0.0
    match_source: str = "unmatched"  # "thumb_cache" | "detail_ocr" | "unmatched"
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    art_crop: np.ndarray | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("art_crop", None)
        return d


@dataclass
class FormationParseResult:
    is_formation_page: bool
    uma_name_raw: str = ""
    uma_id: int | None = None
    uma_cn_name: str = ""
    uma_stars: int | None = None
    cards: list[FormationCardSlot] = field(default_factory=list)
    detail_taps_performed: int = 0
    message: str = ""

    @property
    def matched_card_count(self) -> int:
        return sum(1 for c in self.cards if c.matched_card_id is not None)

    @property
    def unmatched_slots(self) -> list[int]:
        return [c.slot_index for c in self.cards if c.matched_card_id is None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_formation_page": self.is_formation_page,
            "uma_name_raw": self.uma_name_raw,
            "uma_id": self.uma_id,
            "uma_cn_name": self.uma_cn_name,
            "uma_stars": self.uma_stars,
            "matched_card_count": self.matched_card_count,
            "unmatched_slots": self.unmatched_slots,
            "detail_taps_performed": self.detail_taps_performed,
            "message": self.message,
            "cards": [c.to_dict() for c in self.cards],
        }


def is_formation_screen(image: Image.Image, ocr: OcrEngine, layout: dict[str, Any] | None = None) -> bool:
    """Return True if the normalized 720x1280 frame shows the '编成信息' modal."""
    img = normalize_to_canvas(image)
    fcfg = _resolve_formation_cfg(layout)
    title = _norm_text(ocr.read_line(_crop_box(img, fcfg["modal_title"])))
    if "编成信息" in title or ("编成" in title and "信息" in title):
        return True
    return False


def _count_formation_uma_stars(arr: np.ndarray, fcfg: dict[str, Any]) -> int:
    y0, y1 = [int(v) for v in fcfg["uma_stars_y"]]
    stars = 0
    for sx0, sx1 in fcfg["uma_stars_x"]:
        patch = arr[y0:y1, int(sx0) : int(sx1)]
        if patch.size == 0:
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        gold = (hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 34) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 190)
        if float(gold.mean()) >= 0.25:
            stars += 1
    return max(1, min(5, stars)) if stars > 0 else 3


def _parse_level_from_text(text: str) -> int | None:
    m = re.search(r"(?:等级|lv\.?)\s*(\d{1,2})", text, re.IGNORECASE)
    if m:
        val = int(m.group(1))
        if 1 <= val <= 50:
            return val
    nums = [int(x) for x in re.findall(r"\d{2}", text) if 15 <= int(x) <= 50]
    return nums[-1] if nums else None


def _reconcile_ssr_lb(diamond_count: int, level: int | None) -> int:
    lb = max(0, min(4, int(diamond_count)))
    if level is not None and 25 <= level <= 50:
        # SSR cap by LB: 0LB=30, 1LB=35, 2LB=40, 3LB=45, 4LB=50
        min_lb_for_level = max(0, min(4, (int(level) - 26) // 5))
        lb = max(lb, min_lb_for_level)
    return lb


def _anchor_formation_cfg(arr_rgb: np.ndarray, fcfg: dict[str, Any]) -> dict[str, Any]:
    """Dynamically anchor ``uma_name`` / ``uma_stars`` / ``cards`` Y-coords to green section bars.

    Prevents scenario header banners (e.g. UAF ``Ready GO!``) from shifting ROIs and tap targets
    onto ``效果一览``; falls back safely to the static layout coordinates if bars are absent.
    """
    if arr_rgb.ndim != 3 or arr_rgb.shape[0] < 900 or arr_rgb.shape[1] < 500:
        return fcfg
    hsv = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2HSV)
    gmask = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 65) & (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 120)
    # Scan left/mid width (x=40..500) to avoid right-side buttons like 因子一览 / 效果一览.
    row_frac = gmask[:, 40:500].mean(axis=1)
    bands: list[tuple[int, int]] = []
    in_band = False
    start_y = 0
    for y in range(100, min(860, len(row_frac))):
        if row_frac[y] >= 0.35 and not in_band:
            in_band = True
            start_y = y
        elif row_frac[y] < 0.35 and in_band:
            in_band = False
            if 14 <= (y - start_y) <= 36:
                bands.append((start_y, y))
    if not bands:
        return fcfg

    uma_bar = next((b for b in bands if 100 <= b[0] <= 340), None)
    assist_bar = next((b for b in reversed(bands) if 540 <= b[0] <= 840), None)
    if uma_bar is None and assist_bar is None:
        return fcfg

    anchored = json.loads(json.dumps(fcfg))
    if uma_bar is not None:
        u_bot = uma_bar[1]
        old_un = anchored["uma_name"]
        new_un_y0 = u_bot + 40
        if abs(new_un_y0 - int(old_un[1])) <= 180:
            un_h = int(old_un[3]) - int(old_un[1])
            anchored["uma_name"] = [int(old_un[0]), new_un_y0, int(old_un[2]), new_un_y0 + un_h]
            old_sy0, old_sy1 = int(anchored["uma_stars_y"][0]), int(anchored["uma_stars_y"][1])
            sy_h = max(16, old_sy1 - old_sy0)
            new_sy0 = u_bot + 131
            if abs(new_sy0 - old_sy0) <= 180:
                anchored["uma_stars_y"] = [new_sy0, new_sy0 + sy_h]

    if assist_bar is not None:
        ccfg = anchored["cards"]
        old_y0 = int(ccfg["y0"])
        dy = (assist_bar[1] + 15) - old_y0
        if abs(dy) <= 180 and dy != 0:
            ccfg["y0"] = old_y0 + dy
            ccfg["y1"] = int(ccfg["y1"]) + dy
            for k in ("friend_ribbon_y", "diamonds_y_normal", "diamonds_y_friend"):
                if k in ccfg and len(ccfg[k]) == 2:
                    ccfg[k] = [int(ccfg[k][0]) + dy, int(ccfg[k][1]) + dy]
    return anchored


def parse_formation_frame(
    image: Image.Image,
    ocr: OcrEngine,
    layout: dict[str, Any] | None = None,
    uma_index: UmaIndex | None = None,
    card_catalog: SupportCardCatalog | None = None,
    thumb_matcher: CardThumbMatcher | None = None,
    require_header: bool = True,
) -> FormationParseResult:
    """Parse a single '编成信息' frame: Uma name/ID/stars + 6 support card types, LBs, and cached IDs."""
    img = normalize_to_canvas(image)
    fcfg = _resolve_formation_cfg(layout)

    if require_header and not is_formation_screen(img, ocr, layout):
        return FormationParseResult(
            is_formation_page=False,
            message="当前画面不是「编成信息」界面，请先在游戏内打开「编成信息」弹窗后重试。",
        )

    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    fcfg = _anchor_formation_cfg(arr, fcfg)
    hsv_full = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)

    # 1) Trained Uma name + ID + stars
    name_boxes = sorted(ocr.read(_crop_box(img, fcfg["uma_name"])), key=lambda b: (b.y0, b.x0))
    uma_raw = "".join(_norm_text(b.text) for b in name_boxes if b.text.strip())
    u_idx = uma_index if uma_index is not None else UmaIndex.load()
    matched_uma = u_idx.match(uma_raw, min_ratio=0.62)
    uma_id = int(matched_uma["uma_id"]) if matched_uma is not None else None
    uma_cn_name = str(matched_uma.get("cn_name", "")) if matched_uma is not None else uma_raw
    uma_stars = _count_formation_uma_stars(arr, fcfg)

    # 2) 6 Support Cards
    ccfg = fcfg["cards"]
    x_start = int(ccfg["x_start"])
    x_step = int(ccfg["x_step"])
    card_w = int(ccfg["width"])
    y0 = int(ccfg["y0"])
    y1 = int(ccfg["y1"])
    bdx0, bdy0, bdx1, bdy1 = [int(v) for v in ccfg["badge_offset"]]
    adx0, ady0, adx1, ady1 = [int(v) for v in ccfg["art_offset"]]
    fry0, fry1 = [int(v) for v in ccfg["friend_ribbon_y"]]
    dyn0, dyn1 = [int(v) for v in ccfg["diamonds_y_normal"]]
    dyf0, dyf1 = [int(v) for v in ccfg["diamonds_y_friend"]]
    ddx_start = int(ccfg["diamond_dx_start"])
    ddx_step = int(ccfg["diamond_dx_step"])
    dd_w = int(ccfg["diamond_width"])
    ln_off = [int(v) for v in ccfg["level_normal_offset"]]
    lf_off = [int(v) for v in ccfg["level_friend_offset"]]

    catalog = card_catalog if card_catalog is not None else SupportCardCatalog.load()
    matcher = thumb_matcher if thumb_matcher is not None else CardThumbMatcher()

    slots: list[FormationCardSlot] = []
    for i in range(6):
        cx0 = x_start + i * x_step
        cx1 = cx0 + card_w

        # Card type badge (top-right icon)
        badge_patch = arr[y0 + bdy0 : y0 + bdy1, cx0 + bdx0 : cx0 + bdx1]
        ctype_key = classify_formation_card_badge(badge_patch)
        ctype_id = CARD_TYPE_KEY_TO_ID.get(ctype_key, 0)

        # Friend-borrowed pink ribbon detection at bottom of card
        bot_hsv = hsv_full[fry0:fry1, cx0 + 10 : cx1 - 10]
        pink_ratio = (
            float(((bot_hsv[:, :, 0] >= 155) & (bot_hsv[:, :, 1] >= 100) & (bot_hsv[:, :, 2] >= 170)).mean())
            if bot_hsv.size > 0
            else 0.0
        )
        is_borrow = pink_ratio >= 0.30

        # 4 cyan LB diamonds
        dy0, dy1 = (dyf0, dyf1) if is_borrow else (dyn0, dyn1)
        lit_diamonds = 0
        for d in range(4):
            dx0 = cx0 + ddx_start + d * ddx_step
            dx1 = dx0 + dd_w
            dpatch = hsv_full[dy0:dy1, dx0:dx1]
            if dpatch.size == 0:
                continue
            cyan_r = float(
                (
                    (dpatch[:, :, 0] >= 84)
                    & (dpatch[:, :, 0] <= 118)
                    & (dpatch[:, :, 1] >= 90)
                    & (dpatch[:, :, 2] >= 140)
                ).mean()
            )
            if cyan_r >= 0.11:
                lit_diamonds += 1

        # Level OCR cross-check
        lo = lf_off if is_borrow else ln_off
        lv_crop = _crop_box(img, (cx0 + lo[0], y0 + lo[1], cx0 + lo[2], y0 + lo[3]))
        lv_txt = ocr.read_line(lv_crop, upscale=2.5)
        level = _parse_level_from_text(lv_txt)
        lb = _reconcile_ssr_lb(lit_diamonds, level)

        # Clean inner artwork crop (excludes SSR/type badges, scenario-link banner, LB/Lv/borrow ribbon)
        raw_art = arr[y0 + ady0 : y0 + ady1, cx0 + adx0 : cx0 + adx1]
        art_crop = CardThumbMatcher.normalize_crop(raw_art)

        cid, score = matcher.match(art_crop, expected_card_type_id=ctype_id)
        cname = ""
        source = "unmatched"
        if cid is not None:
            card_meta = catalog.get(cid)
            cname = str((card_meta or {}).get("cn_full_name") or (card_meta or {}).get("cn_name") or cid)
            source = "thumb_cache"

        slots.append(
            FormationCardSlot(
                slot_index=i,
                card_type_key=ctype_key,
                card_type_id=ctype_id,
                lb=lb,
                lb_diamonds=lit_diamonds,
                level=level,
                is_friend_borrow=is_borrow,
                matched_card_id=cid,
                matched_card_name=cname,
                match_score=score,
                match_source=source,
                bbox=(cx0, y0, cx1, y1),
                art_crop=art_crop,
            )
        )

    return FormationParseResult(
        is_formation_page=True,
        uma_name_raw=uma_raw,
        uma_id=uma_id,
        uma_cn_name=uma_cn_name,
        uma_stars=uma_stars,
        cards=slots,
    )


def match_support_card_from_ocr(
    ocr_lines: list[str],
    card_catalog: SupportCardCatalog,
    expected_card_type_id: int | None = None,
) -> tuple[int | None, str, float]:
    """Match OCR lines from a '协助卡详情' popup header against ``SupportCardCatalog``."""
    noise_prefixes = ("协助卡详情", "支援卡详情", "等级", "lv", "上限", "固有", "持有", "效果", "超稀有", "ssr", "sr")
    cleaned: list[str] = []
    for line in ocr_lines:
        s = _norm_text(line)
        if not s or s.isdigit():
            continue
        low = s.lower()
        if any(low.startswith(p) for p in noise_prefixes):
            continue
        if re.fullmatch(r"\d+/\d+", s):
            continue
        cleaned.append(s)

    if not cleaned:
        return (None, "", 0.0)

    queries: list[str] = []
    for idx, line in enumerate(cleaned):
        if ("[" in line or "]" in line) and idx + 1 < len(cleaned):
            queries.append(f"{line}{cleaned[idx + 1]}")
        queries.append(line)
    if len(cleaned) >= 2:
        queries.append(f"{cleaned[0]}{cleaned[1]}")
    queries = list(dict.fromkeys(q for q in queries if len(q) >= 2))

    best_cid: int | None = None
    best_name = ""
    best_raw = 0.0
    best_eff = 0.0

    for cid, card in card_catalog.cards.items():
        ctype = int(card.get("card_type", -1))
        full_n = _norm_text(str(card.get("cn_full_name") or ""))
        short_n = _norm_text(str(card.get("cn_name") or ""))
        # Strip leading [速] tag on short_n for character-only comparison
        short_bare = re.sub(r"^\[[^\]]+\]", "", short_n)
        targets = [t for t in (full_n, short_n, short_bare) if t]

        card_raw = 0.0
        for q in queries:
            for tgt in targets:
                if q == tgt:
                    score = 1.0
                elif len(q) >= 4 and (q in tgt or tgt in q):
                    score = 0.85 + 0.14 * SequenceMatcher(None, q, tgt).ratio()
                else:
                    score = SequenceMatcher(None, q, tgt).ratio()
                if score > card_raw:
                    card_raw = score

        eff = card_raw
        if expected_card_type_id is not None and ctype == int(expected_card_type_id):
            eff += 0.12
        if eff > best_eff:
            best_eff = eff
            best_raw = card_raw
            best_cid = int(cid)
            best_name = str(card.get("cn_full_name") or card.get("cn_name") or cid)

    if best_cid is not None and best_raw >= 0.58:
        return (best_cid, best_name, round(best_raw, 4))
    return (None, "", round(best_raw, 4))


def parse_card_detail_popup(
    image: Image.Image,
    ocr: OcrEngine,
    layout: dict[str, Any] | None = None,
    card_catalog: SupportCardCatalog | None = None,
    expected_card_type_id: int | None = None,
) -> dict[str, Any] | None:
    """Parse a '协助卡详情' popup if currently displayed; returns None if not a card detail popup."""
    img = normalize_to_canvas(image)
    fcfg = _resolve_formation_cfg(layout)
    dcfg = fcfg["card_detail"]

    title = _norm_text(ocr.read_line(_crop_box(img, dcfg["modal_title"])))
    if "编成信息" in title:
        return None
    if not ("协助卡" in title or "支援卡" in title or "详情" in title):
        return None

    boxes = sorted(ocr.read(_crop_box(img, dcfg["name_region"])), key=lambda b: (b.y0, b.x0))
    lines = [b.text for b in boxes if b.text.strip()]
    catalog = card_catalog if card_catalog is not None else SupportCardCatalog.load()
    cid, cname, score = match_support_card_from_ocr(lines, catalog, expected_card_type_id=expected_card_type_id)

    # Locate "关闭" button center via OCR in the bottom band (safe fallback to default modal close point)
    close_pt = tuple(int(v) for v in dcfg["close_button"])
    csx0, csy0, csx1, csy1 = [int(v) for v in dcfg["close_search_region"]]
    close_boxes = ocr.read(_crop_box(img, (csx0, csy0, csx1, csy1)))
    for cb in close_boxes:
        if "关闭" in _norm_text(cb.text):
            close_pt = (csx0 + (cb.x0 + cb.x1) // 2, csy0 + (cb.y0 + cb.y1) // 2)
            break

    return {
        "title": title,
        "ocr_lines": lines,
        "card_id": cid,
        "card_name": cname,
        "score": score,
        "close_button": close_pt,
    }


def scan_formation_hybrid(
    grab_fn: Callable[[], Image.Image],
    ocr: OcrEngine,
    layout: dict[str, Any] | None = None,
    tap_fn: Callable[[int, int], None] | None = None,
    long_press_fn: Callable[[int, int, int], None] | None = None,
    uma_index: UmaIndex | None = None,
    card_catalog: SupportCardCatalog | None = None,
    thumb_matcher: CardThumbMatcher | None = None,
    allow_tap_detail: bool = True,
    sleep_fn: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> FormationParseResult:
    """Hybrid formation reader: 0-click fingerprint match + read-only detail-popup OCR for unseen cards."""
    wait = sleep_fn or time.sleep
    catalog = card_catalog if card_catalog is not None else SupportCardCatalog.load()
    matcher = thumb_matcher if thumb_matcher is not None else CardThumbMatcher()

    frame = grab_fn()
    result = parse_formation_frame(
        frame,
        ocr=ocr,
        layout=layout,
        uma_index=uma_index,
        card_catalog=catalog,
        thumb_matcher=matcher,
        require_header=True,
    )
    if not result.is_formation_page:
        return result

    unmatched = [slot for slot in result.cards if slot.matched_card_id is None]
    if not unmatched or not allow_tap_detail or tap_fn is None:
        return result

    for slot in unmatched:
        if cancel_event is not None and cancel_event.is_set():
            break

        x0, y0, x1, y1 = slot.bbox
        cx = (x0 + x1) // 2
        cy = (y0 + y1) // 2 - 6

        # Try read-only single tap first; if still on 编成信息, fall back to read-only long-press
        tap_fn(cx, cy)
        result.detail_taps_performed += 1
        wait(0.55)
        popup_frame = grab_fn()
        detail = parse_card_detail_popup(
            popup_frame,
            ocr=ocr,
            layout=layout,
            card_catalog=catalog,
            expected_card_type_id=slot.card_type_id,
        )

        if detail is None and long_press_fn is not None and is_formation_screen(popup_frame, ocr, layout):
            long_press_fn(cx, cy, 650)
            result.detail_taps_performed += 1
            wait(0.45)
            popup_frame = grab_fn()
            detail = parse_card_detail_popup(
                popup_frame,
                ocr=ocr,
                layout=layout,
                card_catalog=catalog,
                expected_card_type_id=slot.card_type_id,
            )

        if detail is None:
            # Did not open a recognized card detail modal; abort further taps safely.
            if not is_formation_screen(popup_frame, ocr, layout):
                break
            continue

        if detail.get("card_id") is not None:
            cid = int(detail["card_id"])
            slot.matched_card_id = cid
            slot.matched_card_name = str(detail.get("card_name") or "")
            slot.match_score = float(detail.get("score") or 0.0)
            slot.match_source = "detail_ocr"
            if slot.art_crop is not None:
                cmeta = catalog.get(cid) or {}
                matcher.register(
                    card_id=cid,
                    crop_rgb=slot.art_crop,
                    card_type_id=int(cmeta.get("card_type", slot.card_type_id)),
                    cn_name=str(cmeta.get("cn_full_name") or cmeta.get("cn_name") or slot.matched_card_name),
                )

        # Close card detail popup safely and verify return to 编成信息
        close_x, close_y = detail["close_button"]
        tap_fn(close_x, close_y)
        wait(0.45)
        back_frame = grab_fn()
        if not is_formation_screen(back_frame, ocr, layout):
            wait(0.35)
            back_frame = grab_fn()
            if not is_formation_screen(back_frame, ocr, layout):
                # Safety stop: never blind-click if return verification fails
                break

    return result
