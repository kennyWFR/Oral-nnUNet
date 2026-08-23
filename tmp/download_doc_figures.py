# -*- coding: utf-8 -*-
"""Serial download of documentation figures (Wikimedia / GitHub)."""
from __future__ import annotations

import hashlib
import time
import urllib.error
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent / "tech_scheme_figures" / "ref"
OUT.mkdir(parents=True, exist_ok=True)

UA = (
    "OralStoneTechDoc/1.0 (educational; local course notes; "
    "https://github.com/; python-urllib)"
)

# Prefer PNG thumbs so Markdown preview can render them.
JOBS = [
    {
        "name": "precision_recall.png",
        "urls": [
            "https://upload.wikimedia.org/wikipedia/commons/thumb/2/26/Precisionrecall.svg/960px-Precisionrecall.svg.png",
            "https://commons.wikimedia.org/wiki/Special:FilePath/Precisionrecall.svg?width=960",
        ],
    },
    {
        "name": "iou_boxes.jpg",
        "urls": [
            "https://upload.wikimedia.org/wikipedia/commons/2/2d/Intersection_over_Union_-_object_detection_bounding_boxes.jpg",
            "https://commons.wikimedia.org/wiki/Special:FilePath/Intersection_over_Union_-_object_detection_bounding_boxes.jpg",
        ],
    },
    {
        "name": "sensitivity_specificity.png",
        "urls": [
            "https://upload.wikimedia.org/wikipedia/commons/thumb/e/e7/Sensitivity_and_specificity.svg/960px-Sensitivity_and_specificity.svg.png",
            "https://commons.wikimedia.org/wiki/Special:FilePath/Sensitivity_and_specificity.svg?width=960",
        ],
    },
    {
        "name": "correlation_examples.png",
        "urls": [
            "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d4/Correlation_examples2.svg/1280px-Correlation_examples2.svg.png",
            "https://commons.wikimedia.org/wiki/Special:FilePath/Correlation_examples2.svg?width=1280",
        ],
    },
    {
        "name": "decision_tree_vs_rf.png",
        "urls": [
            "https://upload.wikimedia.org/wikipedia/commons/6/6f/Decision_Tree_vs._Random_Forest.png",
            "https://commons.wikimedia.org/wiki/Special:FilePath/Decision_Tree_vs._Random_Forest.png",
            "https://upload.wikimedia.org/wikipedia/commons/c/c7/Random_forest_explain.png",
        ],
    },
    {
        "name": "shap_header.png",
        "urls": [
            "https://raw.githubusercontent.com/shap/shap/master/docs/artwork/shap_header.png",
            "https://cdn.jsdelivr.net/gh/shap/shap@master/docs/artwork/shap_header.png",
        ],
    },
]


def fetch(url: str, dest: Path) -> bool:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = resp.read()
            ctype = (resp.headers.get("Content-Type") or "").lower()
        if len(data) < 2000:
            print(f"  too small ({len(data)} B) {url}")
            return False
        if "text/html" in ctype:
            print(f"  got HTML instead of image: {url}")
            return False
        dest.write_bytes(data)
        print(f"  saved {dest.name} ({len(data)} B) from {url}")
        return True
    except Exception as exc:
        print(f"  fail {url} -> {exc}")
        return False


def main() -> None:
    for i, job in enumerate(JOBS, 1):
        dest = OUT / job["name"]
        print(f"\n[{i}/{len(JOBS)}] {job['name']}")
        if dest.exists() and dest.stat().st_size > 2000 and job["name"] != "decision_tree_vs_rf.png":
            # still refresh missing ones; keep good existing files
            if job["name"] in {"precision_recall.png"}:
                pass
            elif dest.stat().st_size > 5000:
                print(f"  exists ({dest.stat().st_size} B), skip")
                if i < len(JOBS):
                    time.sleep(8)
                continue
        ok = False
        for url in job["urls"]:
            ok = fetch(url, dest)
            if ok:
                break
            print("  wait 20s then retry next URL...")
            time.sleep(20)
        if not ok:
            print(f"  STILL MISSING: {job['name']}")
        if i < len(JOBS):
            print("  cooldown 12s (avoid Wikimedia 429)")
            time.sleep(12)
    print("\n=== result ===")
    for p in sorted(OUT.iterdir()):
        print(f"{p.name:40s} {p.stat().st_size:8d}")


if __name__ == "__main__":
    main()
