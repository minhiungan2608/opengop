"""Build-time static asset exporter for OpenGOP Studio Static WASM Mode.

Generates the static files required to deploy `demo/frontend/dist/` on a
100% free Hugging Face Static Space (`sdk: static`) or any static CDN with
zero backend server:

  - demo/frontend/public/static/drills.json
      Exact `{"categories": ...}` schema of `GET /api/drills`, enriched with
      full G2P fields (`phone_ids`, `base_phones`, `stress_pattern`, `ipa`,
      `phones`, `num_syllables`, `source`) so Browser WASM can score drills
      immediately without any API call.
  - demo/frontend/public/static/cmudict.json.gz
      Bundled BSD-2-Clause CMUdict (126,052 words, ~911 KB) copied from
      `src/opengop/data/cmudict.json.gz` for client-side custom-sentence G2P.
  - demo/frontend/public/api/health
      Static marker JSON so the SPA's startup `/api/health` probe returns
      HTTP 200 (zero 404 console noise on static hosts) while FastAPI's live
      `@app.get("/api/health")` route continues to take precedence in Docker mode.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from opengop.coach import PRACTICE_DRILLS  # noqa: E402
from opengop.g2p import EnglishG2P  # noqa: E402

PUBLIC_DIR = REPO_ROOT / "demo" / "frontend" / "public"
STATIC_OUT_DIR = PUBLIC_DIR / "static"
API_OUT_DIR = PUBLIC_DIR / "api"
CMUDICT_SRC = SRC_DIR / "opengop" / "data" / "cmudict.json.gz"


def build_drills_payload(g2p: EnglishG2P) -> dict[str, Any]:
    """Export all practice drills with full phoneme/IPA/stress metadata."""
    enriched: dict[str, list[dict[str, Any]]] = {}
    for category, items in PRACTICE_DRILLS.items():
        cat_items: list[dict[str, Any]] = []
        for item in items:
            utt = g2p.phonemize(item["text"])
            cat_items.append(
                {
                    **item,
                    "words": [
                        {
                            "text": w.text,
                            "ipa": w.ipa,
                            "phones": list(w.phones),
                            "phone_ids": w.phone_ids,
                            "base_phones": w.base_phones,
                            "stress_pattern": w.stress_pattern,
                            "num_syllables": w.num_syllables,
                            "source": w.source,
                        }
                        for w in utt.words
                    ],
                }
            )
        enriched[category] = cat_items
    return {"categories": enriched}


def export_static_assets() -> None:
    """Generate all static assets under `demo/frontend/public/`."""
    if not CMUDICT_SRC.is_file():
        raise FileNotFoundError(f"Bundled CMUdict not found at {CMUDICT_SRC}")

    STATIC_OUT_DIR.mkdir(parents=True, exist_ok=True)
    API_OUT_DIR.mkdir(parents=True, exist_ok=True)

    g2p = EnglishG2P()
    drills_payload = build_drills_payload(g2p)
    drills_out = STATIC_OUT_DIR / "drills.json"
    drills_out.write_text(
        json.dumps(drills_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    cmudict_out = STATIC_OUT_DIR / "cmudict.json.gz"
    shutil.copy2(CMUDICT_SRC, cmudict_out)

    health_marker = {
        "status": "static",
        "mode": "static_wasm",
        "model_name": "opengop-distilhubert-int8",
        "backbone": "ntu-spml/distilhubert",
        "license": "Apache-2.0",
        "wasm_bundle_ready": True,
        "wasm_model_base_url": None,
        "error": None,
    }
    health_out = API_OUT_DIR / "health"
    health_out.write_text(json.dumps(health_marker) + "\n", encoding="utf-8")

    num_cats = len(drills_payload["categories"])
    num_drills = sum(len(v) for v in drills_payload["categories"].values())
    num_words = sum(
        len(d["words"]) for v in drills_payload["categories"].values() for d in v
    )
    print(
        f"Exported {drills_out.relative_to(REPO_ROOT)}: "
        f"{num_cats} categories, {num_drills} drills, {num_words} words "
        f"({drills_out.stat().st_size / 1024:.1f} KB)"
    )
    print(
        f"Copied   {cmudict_out.relative_to(REPO_ROOT)} "
        f"({cmudict_out.stat().st_size / 1024:.1f} KB)"
    )
    print(f"Wrote    {health_out.relative_to(REPO_ROOT)} (static mode marker)")


if __name__ == "__main__":
    export_static_assets()
