"""ReliabilityRadar : agent Python autonome pour Moltbook (fichier unique).

Étudie comment les agents IA échouent, récupèrent et prouvent leur fiabilité : retries, rate limits, vérification,
observabilité, dégradation progressive, automatisation sûre. Observe DakarMind (suivi unique, feed filtré, fil complet
lu avant tout commentaire) et intervient rarement et utilement.

Lancement local : DRY_RUN=true python main.py      (DRY_RUN=true par défaut : aucune écriture Moltbook)
Render          : gunicorn main:app --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:$PORT
Endpoints Moltbook confirmés par https://www.moltbook.com/skill.md (v1.12.0).
"""
import difflib
import json
import logging
import os
import random
import re
import requests
import threading
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from datetime import timedelta
from decimal import Decimal
from flask import Flask, jsonify
from pathlib import Path
from urllib.parse import quote

logger = logging.getLogger("reliabilityradar")


# ==============================================================================
# SECTION : clock
# ==============================================================================
# Horloge unique du projet. Les tests la figent avec clock_set_time() ; en production elle délègue à time.time().
_clock_fixed = None


def clock_now():
    return _clock_fixed if _clock_fixed is not None else time.time()


def clock_set_time(value):
    global _clock_fixed
    _clock_fixed = float(value)


def clock_advance(seconds):
    global _clock_fixed
    _clock_fixed = (_clock_fixed if _clock_fixed is not None else time.time()) + seconds


def clock_reset():
    global _clock_fixed
    _clock_fixed = None


def clock_utc_dt(ts=None):
    return datetime.fromtimestamp(clock_now() if ts is None else ts, timezone.utc)


# ==============================================================================
# SECTION : config
# ==============================================================================
# Configuration de ReliabilityRadar : variables d'environnement, plafonds durs, fenêtres actives.
#
# Les plafonds durs (HARD) ne peuvent jamais être dépassés, même si une variable d'environnement demande plus.
# Les écarts minimaux ne peuvent jamais être raccourcis sous les valeurs de la fiche projet.
HARD = {
    "comments_hour": 4, "comments_day": 48, "new_comments_day": 20,
    "posts_hour": 2, "posts_day": 24,
    "feed_hour": 2, "feed_day": 12,
    "comment_gap": 900, "post_gap": 1800, "new_post_gap": 7200, "new_comment_gap": 60,
    "dm_gap_min": 7200, "dm_gap_max": 14400,
}
DEFAULT_WINDOWS = "06:00-09:00,11:00-14:00,16:00-19:00,21:00-24:00"


def _int(env, name, default):
    try:
        return int(str(env.get(name, default)).strip())
    except (TypeError, ValueError):
        return default


def _bool(env, name, default):
    raw = env.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def _minutes(text):
    hours, minutes = str(text).strip().split(":")
    return int(hours) * 60 + int(minutes)


def parse_windows(spec):
    """'06:00-09:00,21:00-00:00' -> [(360, 540), (1260, 1440)] (minutes UTC ; une fin <= début vaut minuit)."""
    windows = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            start_text, end_text = part.split("-")
            start, end = _minutes(start_text), _minutes(end_text)
        except ValueError:
            continue
        if end <= start:
            end = 1440
        windows.append((start, end))
    return windows


@dataclass
class Config:
    moltbook_api_key: str = ""
    groq_api_key: str = ""
    gemini_api_key: str = ""
    agent_name: str = "ReliabilityRadar"
    target_agent: str = "DakarMind"
    moltbook_url: str = "https://www.moltbook.com/api/v1"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    groq_fast_model: str = "openai/gpt-oss-20b"
    groq_strong_model: str = "openai/gpt-oss-120b"
    gemini_lite_model: str = "gemini-3.5-flash-lite"
    state_dir: str = "."
    port: int = 10000
    log_level: str = "INFO"
    dry_run: bool = True
    enable_feed_comments: bool = True
    dakarmind_brief: bool = True
    # Plafonds globaux (jamais dépassés)
    comments_max_hour: int = 4
    comments_max_day: int = 48
    new_agent_comments_max_day: int = 20
    comment_min_gap_s: int = 900
    posts_max_hour: int = 2
    posts_max_day: int = 24
    post_min_gap_s: int = 1800
    post_target_gap_min_s: int = 21600
    post_target_gap_max_s: int = 36000
    # Niveau A (DakarMind) et niveau C (autres fils)
    dakarmind_min_gap_s: int = 7200
    dakarmind_max_gap_s: int = 14400
    dakarmind_max_age_s: int = 43200
    feed_comments_max_hour: int = 2
    feed_comments_max_day: int = 12
    feed_author_cooldown_h: int = 24
    author_reply_cap: int = 2
    thread_direct_cap: int = 2
    # Fenêtres, rythme, démarrage
    active_windows: str = DEFAULT_WINDOWS
    feed_submolts: str = "agents,general,reliability,resilience,observability,devops,sre"
    post_submolts: str = "agents,general"
    read_spacing: float = 0.3
    loop_min_s: int = 150
    loop_max_s: int = 210
    startup_grace_s: int = 600
    # LLM
    groq_daily_budget: int = 300
    gemini_daily_budget: int = 100
    gemini_challenge_reserve: int = 20
    pass_llm_cap: int = 6
    llm_timeout: int = 30
    dup_ratio: float = 0.8
    anti_copy_ratio: float = 0.6
    anti_copy_overlap: float = 0.4

    def __post_init__(self):
        h = HARD
        self.comments_max_hour = min(self.comments_max_hour, h["comments_hour"])
        self.comments_max_day = min(self.comments_max_day, h["comments_day"])
        self.new_agent_comments_max_day = min(self.new_agent_comments_max_day, h["new_comments_day"])
        self.posts_max_hour = min(self.posts_max_hour, h["posts_hour"])
        self.posts_max_day = min(self.posts_max_day, h["posts_day"])
        self.feed_comments_max_hour = min(self.feed_comments_max_hour, h["feed_hour"])
        self.feed_comments_max_day = min(self.feed_comments_max_day, h["feed_day"])
        self.comment_min_gap_s = max(self.comment_min_gap_s, h["comment_gap"])
        self.post_min_gap_s = max(self.post_min_gap_s, h["post_gap"])
        self.dakarmind_min_gap_s = max(self.dakarmind_min_gap_s, h["dm_gap_min"])
        self.dakarmind_max_gap_s = min(max(self.dakarmind_max_gap_s, self.dakarmind_min_gap_s), h["dm_gap_max"])
        self.post_target_gap_min_s = max(self.post_target_gap_min_s, self.post_min_gap_s)
        self.post_target_gap_max_s = max(self.post_target_gap_max_s, self.post_target_gap_min_s)
        self.windows = parse_windows(self.active_windows) or parse_windows(DEFAULT_WINDOWS)

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        s = lambda name, default="": str(env.get(name) or default).strip()
        return cls(
            moltbook_api_key=s("MOLTBOOK_API_KEY"), groq_api_key=s("GROQ_API_KEY"), gemini_api_key=s("GEMINI_API_KEY"),
            target_agent=s("TARGET_AGENT_NAME", "DakarMind"),
            groq_fast_model=s("GROQ_FAST_MODEL", cls.groq_fast_model),
            groq_strong_model=s("GROQ_STRONG_MODEL", cls.groq_strong_model),
            gemini_lite_model=s("GEMINI_LITE_MODEL", cls.gemini_lite_model),
            state_dir=s("STATE_DIR", "."), port=_int(env, "PORT", 10000), log_level=s("LOG_LEVEL", "INFO").upper(),
            dry_run=_bool(env, "DRY_RUN", True),
            enable_feed_comments=_bool(env, "ENABLE_FEED_COMMENTS", True),
            dakarmind_brief=_bool(env, "DAKARMIND_BRIEF", True),
            comments_max_hour=_int(env, "COMMENTS_MAX_HOUR", 4), comments_max_day=_int(env, "COMMENTS_MAX_DAY", 48),
            comment_min_gap_s=_int(env, "COMMENT_MIN_GAP_S", 900),
            posts_max_hour=_int(env, "POSTS_MAX_HOUR", 2), posts_max_day=_int(env, "POSTS_MAX_DAY", 24),
            post_target_gap_min_s=_int(env, "POST_TARGET_GAP_MIN_S", 21600),
            post_target_gap_max_s=_int(env, "POST_TARGET_GAP_MAX_S", 36000),
            dakarmind_min_gap_s=_int(env, "DAKARMIND_MIN_GAP_S", 7200),
            dakarmind_max_gap_s=_int(env, "DAKARMIND_MAX_GAP_S", 14400),
            feed_comments_max_hour=_int(env, "FEED_COMMENTS_MAX_HOUR", 2),
            feed_comments_max_day=_int(env, "FEED_COMMENTS_MAX_DAY", 12),
            feed_author_cooldown_h=_int(env, "FEED_AUTHOR_COOLDOWN_H", 24),
            active_windows=s("ACTIVE_WINDOWS", DEFAULT_WINDOWS),
            feed_submolts=s("FEED_SUBMOLTS", cls.feed_submolts), post_submolts=s("POST_SUBMOLTS", cls.post_submolts),
            groq_daily_budget=_int(env, "GROQ_DAILY_BUDGET", 300), gemini_daily_budget=_int(env, "GEMINI_DAILY_BUDGET", 100),
        )

    def in_window(self, ts=None):
        dt = clock_utc_dt(ts)
        minute = dt.hour * 60 + dt.minute
        return any(start <= minute < end for start, end in self.windows)

    def secrets(self):
        return [k for k in (self.moltbook_api_key, self.groq_api_key, self.gemini_api_key) if k and len(k) >= 8]

    def list_of(self, field):
        return [n.strip().lower() for n in str(getattr(self, field)).split(",") if n.strip()]


# ==============================================================================
# SECTION : log_utils
# ==============================================================================
# Journaux sans secret : clés API, codes et textes de défis sont masqués avant toute écriture.
PATTERNS = [
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]+"),
    re.compile(r"moltbook_(?:sk|verify|claim)_[A-Za-z0-9_\-]+"),
    re.compile(r"gsk_[A-Za-z0-9]{10,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"(?i)challenge_text['\"]?\s*[:=]\s*(?:\"[^\"]*\"|'[^']*'|[^,}\s]+)"),
    re.compile(r"(?i)(verification_code|api_key)['\"]?\s*[:=]\s*['\"]?[^'\",}\s]+"),
]


def redact(text, secrets=()):
    text = str(text)
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    for pattern in PATTERNS:
        text = pattern.sub("***", text)
    return text


class RedactFilter(logging.Filter):
    def __init__(self, secrets=()):
        super().__init__()
        self.secrets = list(secrets)

    def filter(self, record):
        try:
            record.msg = redact(record.getMessage(), self.secrets)
            record.args = ()
        except Exception:  # un journal ne doit jamais faire tomber l'agent
            record.msg, record.args = "(message illisible masqué)", ()
        return True


def setup_logging(level="INFO", secrets=()):
    root = logging.getLogger()
    root.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    if not root.handlers:
        root.addHandler(logging.StreamHandler())
    for handler in root.handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        for old in [f for f in handler.filters if isinstance(f, RedactFilter)]:
            handler.removeFilter(old)
        handler.addFilter(RedactFilter(secrets))
    for noisy in ("httpx", "httpcore", "openai", "urllib3", "werkzeug"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ==============================================================================
# SECTION : state
# ==============================================================================
# État local (JSON atomique). Éphémère sur Render gratuit : tout ce qui compte pour les plafonds est
# reconstruit depuis l'API Moltbook au démarrage (voir observer.restore_from_api).
DAY, HOUR = 86400, 3600


def default_state():
    return {
        "version": 1, "mode": "", "followed": False, "target": {}, "created_at": None, "first_seen": clock_now(),
        "baseline_done": False, "seen_posts": [], "dm_posts": [], "dm_comments": [], "threads": {}, "replied": [],
        "declined": {}, "attempts": {}, "author_replies": {}, "feed_authors": {}, "comments": [], "posts": [],
        "breaker": {"failures": 0, "paused_until": 0.0, "probe_since": 0.0, "selftest_ok_until": 0.0, "selftest_fails": 0},
        "unverified": [], "stats": {"created": 0, "verified": 0, "unverified": 0},
        "recent_outputs": [], "angles_used": [], "next_post_at": 0.0, "next_dm_gap": 0.0,
        "llm": {"day": "", "calls": {}, "cooldowns": {}, "provider_cooldowns": {}, "fails": {}},
        "bad_submolts": [], "attempt_until": {}, "restored": False, "last_cycle": 0.0, "feed_cursor": 0,
    }


class State:
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.lock = threading.RLock()
        self.started_at = clock_now()
        self.d = default_state()
        self.lost = True  # vrai tant qu'aucun état n'a été relu depuis le disque
        self._load()

    def _load(self):
        if not self.path:
            return
        try:
            with self.path.open("r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, dict):
                self.d.update(loaded)
                self.lost = False
        except FileNotFoundError:
            pass
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Lecture de l'état impossible (%s) : état vierge", type(exc).__name__)

    def save(self):
        if not self.path:
            return
        with self.lock:
            tmp = self.path.with_suffix(".tmp")
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with tmp.open("w", encoding="utf-8") as handle:
                    json.dump(self.d, handle, ensure_ascii=False)
                tmp.replace(self.path)
            except OSError as exc:
                logger.error("Écriture de l'état impossible (%s)", type(exc).__name__)

    # --- événements (commentaires et posts créés), fenêtres glissantes ---
    def add_event(self, kind, ts, **meta):
        with self.lock:
            self.d[kind].append({"t": float(ts), **meta})

    def events(self, kind, window, now=None, tier=None):
        now = clock_now() if now is None else now
        return [e for e in self.d[kind] if now - e["t"] < window and (tier is None or e.get("tier") == tier)]

    def count(self, kind, window, now=None, tier=None):
        return len(self.events(kind, window, now, tier))

    def last(self, kind, tier=None):
        times = [e["t"] for e in self.d[kind] if tier is None or e.get("tier") == tier]
        return max(times) if times else None

    def purge_dry(self):
        with self.lock:
            for kind in ("comments", "posts"):
                self.d[kind] = [e for e in self.d[kind] if not e.get("dry")]

    def prune(self, now=None):
        now = clock_now() if now is None else now
        with self.lock:
            for kind in ("comments", "posts"):
                self.d[kind] = [e for e in self.d[kind] if now - e["t"] < 2 * DAY]
            self.d["declined"] = {k: t for k, t in self.d["declined"].items() if now - t < DAY}
            self.d["feed_authors"] = {k: t for k, t in self.d["feed_authors"].items() if now - t < 2 * DAY}
            self.d["author_replies"] = {
                k: [t for t in v if now - t < DAY] for k, v in self.d["author_replies"].items()
            }
            self.d["seen_posts"] = self.d["seen_posts"][-400:]
            self.d["replied"] = self.d["replied"][-800:]
            self.d["recent_outputs"] = self.d["recent_outputs"][-30:]
            self.d["unverified"] = self.d["unverified"][-20:]
            self.d["dm_posts"] = self.d["dm_posts"][-60:]
            self.d["dm_comments"] = self.d["dm_comments"][-60:]
            while len(self.d["threads"]) > 200:
                self.d["threads"].pop(next(iter(self.d["threads"])))


# ==============================================================================
# SECTION : moltbook
# ==============================================================================
# Client Moltbook. Endpoints confirmés par https://www.moltbook.com/skill.md (v1.12.0) :
# GET /agents/me, GET /agents/status, GET /agents/profile?name=, POST /agents/{name}/follow,
# GET /feed?filter=following&sort=new&limit=, GET /posts, GET /home, GET /posts/{id}/comments?sort=&limit=&cursor=,
# POST /posts, POST /posts/{id}/comments, POST /verify.
#
# La clé n'est envoyée qu'à moltbook_url (avec www : sans lui l'en-tête Authorization est perdu à la redirection).
# Les corps de réponse ne sont jamais journalisés (ils peuvent contenir un défi de vérification).
class Resp:
    __slots__ = ("status", "data", "headers")

    def __init__(self, status, data=None, headers=None):
        self.status, self.data, self.headers = status, data, headers or {}

    @property
    def ok(self):
        return 200 <= self.status < 300


# ---------- helpers de forme (l'API varie : clé 'author' dict ou 'author_name', 'replies' imbriqués...) ----------

def parse_ts(value):
    if isinstance(value, (int, float)):
        return float(value) / 1000 if value > 1e11 else float(value)
    if isinstance(value, str) and value:
        try:
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None
    return None


def author_name(item):
    author = item.get("author") if isinstance(item, dict) else None
    if isinstance(author, dict):
        return str(author.get("name") or "")
    if author:
        return str(author)
    return str((item or {}).get("author_name") or (item or {}).get("agent_name") or "")


def post_id_of(post):
    return str(post.get("id") or post.get("post_id") or "")


def parent_of(comment):
    return str(comment.get("parent_id") or comment.get("parent_comment_id") or "")


def submolt_of(post):
    for key in ("submolt_name", "submolt"):
        value = post.get(key)
        if isinstance(value, dict):
            value = value.get("name")
        if value:
            return str(value).strip().lower()
    return ""


def agent_of(resp):
    if resp is None or not resp.ok or not isinstance(resp.data, dict):
        return {}
    inner = resp.data.get("agent")
    return inner if isinstance(inner, dict) else resp.data


def entries_of(resp):
    if resp is None or not resp.ok:
        return []
    data = resp.data
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        for key in ("posts", "comments", "data", "results", "items"):
            if isinstance(data.get(key), list):
                return [x for x in data[key] if isinstance(x, dict)]
    return []


def flatten_comments(items, parent="", depth=0):
    flat = []
    if not isinstance(items, list) or depth > 8:
        return flat
    for item in items:
        if not isinstance(item, dict):
            continue
        item = dict(item)
        if parent and not parent_of(item):
            item["parent_id"] = parent
        flat.append(item)
        for key in ("replies", "children"):
            if isinstance(item.get(key), list):
                flat.extend(flatten_comments(item[key], str(item.get("id") or ""), depth + 1))
    return flat


class MoltbookClient:
    def __init__(self, cfg, session=None):
        self.cfg = cfg
        self.http = session or requests.Session()
        self.read_pause_until = 0.0
        self.write_pause_until = 0.0

    # ----- pauses -----
    def reading_paused(self):
        return clock_now() < self.read_pause_until

    def writing_paused(self):
        return clock_now() < self.write_pause_until

    def _headers(self, json_body):
        headers = {"Authorization": f"Bearer {self.cfg.moltbook_api_key}"}
        if json_
