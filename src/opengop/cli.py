"""Command-line interface for OpenGOP (G2P inspection & ONNX INT8 pronunciation scoring)."""

from __future__ import annotations

import argparse
import json
import sys

from opengop.coach import PRACTICE_DRILLS
from opengop.g2p import EnglishG2P
from opengop.scorer import PronunciationAssessor


def _cmd_g2p(args: argparse.Namespace) -> int:
    g2p = EnglishG2P()
    utt = g2p.phonemize(args.text)
    if args.json:
        payload = [
            {
                "word": w.text,
                "ipa": f"/{w.ipa}/",
                "phones": list(w.phones),
                "num_variants": len(w.variants),
                "source": w.source,
            }
            for w in utt.words
        ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    for w in utt.words:
        print(f"{w.text:16s} /{w.ipa}/   {' '.join(w.phones)}   [{w.source}, {len(w.variants)} var]")
    return 0


def _cmd_assess(args: argparse.Namespace) -> int:
    assessor = PronunciationAssessor.from_local(args.model, num_threads=args.threads)
    res = assessor.assess(args.audio, text=args.text)
    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return 0

    u = res.utterance
    print(f"Model: {res.model_name} ({res.mode}) | Audio: {res.duration_sec}s | Latency: {res.latency_ms}ms")
    print(
        f"Utterance Scores (0-10): Accuracy={u.accuracy:.2f} | Fluency={u.fluency:.2f} | "
        f"Prosody={u.prosody:.2f} | Total={u.total:.2f} | Completeness={u.completeness:.2f}"
    )
    if res.words:
        print("\nWord Breakdown:")
        for w in res.words:
            badge = {"good": "[GREEN]", "fair": "[AMBER]", "poor": "[RED]  "}[w.status]
            stress_flag = "" if w.stress_ok else " [STRESS!]"
            print(f"  {badge} {w.text:14s} /{w.ipa:14s}/ {w.score_100:5.1f}% ({w.start_ms:.0f}-{w.end_ms:.0f}ms){stress_flag}")
            for tip in w.tips:
                print(f"          -> {tip.message_vi}")
    return 0


def _cmd_drills(args: argparse.Namespace) -> int:
    cats = [args.category] if args.category else list(PRACTICE_DRILLS.keys())
    for cat in cats:
        items = PRACTICE_DRILLS.get(cat, [])
        print(f"\n=== {cat.upper()} ({len(items)}) ===")
        for it in items:
            print(f"  [{it['id']}] {it['title']}")
            print(f"     Text : {it['text']}")
            print(f"     Focus: {it['focus']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="opengop", description="OpenGOP Pronunciation Assessment CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_g2p = sub.add_parser("g2p", help="Convert English text to ARPAbet + IPA using BSD CMUdict")
    p_g2p.add_argument("text", help="Target English sentence")
    p_g2p.add_argument("--json", action="store_true", help="Output JSON")
    p_g2p.set_defaults(func=_cmd_g2p)

    p_assess = sub.add_parser("assess", help="Assess an audio file using a local ONNX INT8 model")
    p_assess.add_argument("--model", required=True, help="Path to local OpenGOP ONNX model folder")
    p_assess.add_argument("--audio", required=True, help="Path to audio file (.wav/.flac)")
    p_assess.add_argument("--text", default=None, help="Target text (omit for unscripted mode)")
    p_assess.add_argument("--threads", type=int, default=2, help="ONNX CPU intra-op threads")
    p_assess.add_argument("--json", action="store_true", help="Output full JSON report")
    p_assess.set_defaults(func=_cmd_assess)

    p_drills = sub.add_parser("drills", help="List built-in Vietnamese/L2 pronunciation drills")
    p_drills.add_argument("--category", default=None, choices=list(PRACTICE_DRILLS.keys()))
    p_drills.set_defaults(func=_cmd_drills)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
