"""Persist per-client-IP user preferences (e.g. last-used save folder).

Stored in ~/.metis_scala_user_prefs.json, shared with SCALA (R/Shiny).
Structure: { "<client_ip>": { "last_lab_ngs": path, "last_scala_personal": path,
                              "last_dir": path, "updated": iso8601 }, ... }
"last_dir" is the key referenced by SCALA's MyFolder shortcut.
Identification is best-effort (silently disabled when no IP is available).
"""

import json
import os
from datetime import datetime

import streamlit as st

PREFS_FILE = os.path.expanduser("~/.metis_scala_user_prefs.json")


def get_client_ip():
    """Return the client IP, or None (feature is silently disabled)."""
    try:
        xff = st.context.headers.get("X-Forwarded-For")
        if xff:
            return xff.split(",")[0].strip()
        return getattr(st.context, "ip_address", None) or None
    except Exception:
        return None


def _load_prefs():
    if not os.path.exists(PREFS_FILE):
        return {}
    try:
        with open(PREFS_FILE) as f:
            prefs = json.load(f)
        return prefs if isinstance(prefs, dict) else {}
    except Exception:
        return {}


def load_last_dir(key, base=None):
    """Return the folder this IP used last. Only existing dirs under base count."""
    ip = get_client_ip()
    if not ip:
        return None
    d = (_load_prefs().get(ip) or {}).get(key)
    if not d or not isinstance(d, str) or not os.path.isdir(d):
        return None
    if base is not None:
        real_base = os.path.realpath(base)
        if not os.path.realpath(d).startswith(real_base + os.sep):
            return None
    return d


def save_last_dir(key, path):
    """Record the folder this IP used last (skips the write when unchanged)."""
    ip = get_client_ip()
    if not ip or not path:
        return
    try:
        prefs = _load_prefs()
        ent = prefs.get(ip) or {}
        if ent.get(key) == path:
            return
        ent[key] = path
        ent["updated"] = datetime.now().isoformat(timespec="seconds")
        prefs[ip] = ent
        with open(PREFS_FILE, "w") as f:
            json.dump(prefs, f, indent=2, ensure_ascii=False)
    except Exception:
        pass
