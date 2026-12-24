"""Tiny .env loader (no python-dotenv dependency).

Reads KEY=VALUE lines from a .env file and sets the ones DocStruct uses in
``os.environ`` without overwriting variables that are already set. Used so eval tooling can reach the
Ollama-cloud / GROQ credentials without a hard dependency.
"""

from __future__ import annotations

import os
import re
from typing import Dict, Optional

# The .env comes from whatever folder we run in. Any other name is ignored: HTTPS_PROXY or
# SSL_CERT_FILE, for example, would let that folder redirect and read an API key.
_OURS = re.compile(r"(OLLAMA|GROQ|OPENAI)_(API_KEY|BASE_URL)|GEMINI_API_KEY|(DOCSTRUCT|LUMBER)_[A-Z_]+")

# What load_dotenv() set, as opposed to the real environment.
from_file: Dict[str, str] = {}


def load_dotenv(path: Optional[str] = None) -> None:
    """Load DocStruct's own settings from a .env file into os.environ (no overwrite)."""
    candidates = [path] if path else [".env", os.path.join(os.getcwd(), ".env")]
    for candidate in candidates:
        if not candidate or not os.path.exists(candidate):
            continue
        with open(candidate, "r", encoding="utf-8-sig") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if _OURS.fullmatch(key) and key not in os.environ:
                    os.environ[key] = from_file[key] = value
        return
