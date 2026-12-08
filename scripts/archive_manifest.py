#!/usr/bin/env python3
"""20_원본보관/ 의 파일 목록과 체크섬을 기록한다.

원본 보관 폴더는 **한 번 넣으면 수정하지 않는 것**이 원칙이다.
이 스크립트는 그 원칙이 지켜지고 있는지 확인할 수 있게 해준다.

사용법:
    python scripts/archive_manifest.py          # 목록 갱신
    python scripts/archive_manifest.py --check  # 변경 여부만 검사
"""

import hashlib
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "20_원본보관"
MANIFEST = ARCHIVE / "원본_목록.md"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect() -> list[tuple[Path, int, str]]:
    rows = []
    for p in sorted(ARCHIVE.rglob("*")):
        if p.is_file() and p != MANIFEST:
            rows.append((p.relative_to(ARCHIVE), p.stat().st_size, sha256(p)))
    return rows


def load_previous() -> dict[str, str]:
    if not MANIFEST.exists():
        return {}
    prev = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if line.startswith("| `"):
            parts = [c.strip() for c in line.strip("|").split("|")]
            if len(parts) >= 3:
                prev[parts[0].strip("`")] = parts[2]
    return prev


def main() -> None:
    if not ARCHIVE.exists():
        sys.exit(f"보관 폴더 없음: {ARCHIVE}")

    rows = collect()
    if not rows:
        print("보관된 파일이 없습니다.")
        return

    if "--check" in sys.argv:
        prev = load_previous()
        if not prev:
            sys.exit("기존 목록이 없습니다. 먼저 --check 없이 실행하세요.")
        changed = [str(r) for r, _, h in rows if prev.get(str(r)) not in (None, h[:16])]
        added = [str(r) for r, _, _ in rows if str(r) not in prev]
        removed = [k for k in prev if k not in {str(r) for r, _, _ in rows}]
        for label, items in (("변경됨", changed), ("추가됨", added), ("삭제됨", removed)):
            for i in items:
                print(f"[{label}] {i}")
        if not (changed or added or removed):
            print("원본 무결성 이상 없음.")
        elif changed or removed:
            print("\n경고: 원본 보관 파일이 수정/삭제되었습니다. 의도한 것인지 확인하세요.")
        return

    lines = [
        "---",
        f"title: \"원본 보관 목록\"",
        f"updated: {date.today().isoformat()}",
        "---",
        "",
        "# 원본 보관 목록",
        "",
        "> 이 폴더의 파일은 **수정하지 않는다.** 가공이 필요하면 `30_분석/`으로 복사해서 작업한다.",
        "> 무결성 검사: `python scripts/archive_manifest.py --check`",
        "",
        "| 파일 | 크기 | SHA-256 (앞 16자리) |",
        "|---|---|---|",
    ]
    total = 0
    for rel, size, digest in rows:
        total += size
        lines.append(f"| `{rel}` | {size/1e6:.2f} MB | {digest[:16]} |")
    lines += ["", f"총 {len(rows)}개 파일, {total/1e6:.1f} MB", ""]

    MANIFEST.write_text("\n".join(lines), encoding="utf-8")
    print(f"목록 갱신: {MANIFEST.relative_to(ROOT)} ({len(rows)}개 파일)")


if __name__ == "__main__":
    main()
