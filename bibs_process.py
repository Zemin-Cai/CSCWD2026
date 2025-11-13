from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8", errors="replace")


def split_entries(bib_text: str) -> List[str]:
    parts: List[str] = []
    current: List[str] = []
    for line in bib_text.splitlines():
        if line.lstrip().startswith("@"):
            if current:
                parts.append("\n".join(current).strip())
                current = []
        current.append(line)
    if current:
        parts.append("\n".join(current).strip())
    return [p for p in parts if p]


def parse_entry_key_and_type(entry: str) -> Tuple[Optional[str], Optional[str]]:
    m = re.match(r"@([^{\s]+)\s*\{\s*([^,\s]+)", entry, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return None, None
    entry_type, entry_key = m.group(1), m.group(2)
    return entry_key.strip(), entry_type.strip().lower()


def extract_field(entry: str, field_name: str) -> Optional[str]:
    m = re.search(rf"\b{re.escape(field_name)}\s*=\s*(\{{|\")", entry, flags=re.IGNORECASE)
    if not m:
        return None
    start = m.end() - 1  
    opener = entry[start]
    if opener == '"':
        i = start + 1
        buf: List[str] = []
        escaped = False
        while i < len(entry):
            ch = entry[i]
            if ch == '"' and not escaped:
                break
            if ch == "\\" and not escaped:
                escaped = True
                i += 1
                continue
            escaped = False
            buf.append(ch)
            i += 1
        value = "".join(buf)
        return normalize_bibtex_value(value)
    elif opener == '{':
        depth = 0
        i = start
        buf: List[str] = []
        while i < len(entry):
            ch = entry[i]
            if ch == '{':
                depth += 1
                if depth > 1:
                    buf.append(ch)
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    break
                buf.append(ch)
            else:
                buf.append(ch)
            i += 1
        value = "".join(buf)
        return normalize_bibtex_value(value)
    return None


def normalize_bibtex_value(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", value)
    cleaned = cleaned.replace("{", "").replace("}", "").strip()
    return cleaned


def collect_titles_from_bib(bib_path: Path) -> List[Dict[str, str]]:
    bib_text = read_text(bib_path)
    records: List[Dict[str, str]] = []
    for entry in split_entries(bib_text):
        key, etype = parse_entry_key_and_type(entry)
        if not key:
            continue
        title = extract_field(entry, "title")
        if not title:
            continue
        year = extract_field(entry, "year")
        records.append({
            "key": key,
            "type": etype or "",
            "year": (year or infer_year_from_filename(bib_path.name) or "").strip(),
            "title": title,
            "source_file": bib_path.name,
        })
    return records


def infer_year_from_filename(name: str) -> Optional[str]:
    m = re.search(r"(20\d{2})", name)
    if m:
        return m.group(1)
    return None


def write_csv(path: Path, rows: List[Dict[str, str]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def main() -> None:
    project_root = Path(__file__).resolve().parent
    bibs_dir = project_root / "bibs"
    output_dir = project_root / "output"

    if not bibs_dir.exists():
        raise FileNotFoundError(f"Bib 目录不存在: {bibs_dir}")

    all_records: List[Dict[str, str]] = []
    for bib_path in sorted(bibs_dir.glob("**/*.bib")):
        all_records.extend(collect_titles_from_bib(bib_path))

    pruned = [
        {
            "year": r.get("year", ""),
            "key": r.get("key", ""),
            "title": r.get("title", ""),
            "type": r.get("type", ""),
            "source_file": r.get("source_file", ""),
        }
        for r in all_records
        if r.get("title")
    ]
    def sort_key(r: Dict[str, str]) -> Tuple[str, str]:
        return (r.get("year", ""), r.get("key", ""))

    pruned.sort(key=sort_key)

    write_csv(
        output_dir / "titles_all.csv",
        pruned,
        ["year", "key", "title", "type", "source_file"],
    )

    year_to_titles: Dict[str, List[str]] = {}
    for r in pruned:
        y = r.get("year", "") or "unknown"
        year_to_titles.setdefault(y, []).append(r.get("title", ""))

    # for y, titles in year_to_titles.items():
    #     rows = [
    #         r for r in pruned
    #         if (r.get("year", "") or "unknown") == y
    #     ]
    #     write_csv(output_dir / f"titles_{y}.csv", rows, ["year", "key", "title", "type", "source_file"])
    (output_dir).mkdir(parents=True, exist_ok=True)
    with (output_dir / "titles_by_year.json").open("w", encoding="utf-8") as f:
        json.dump(year_to_titles, f, ensure_ascii=False, indent=2)

    total = sum(len(v) for v in year_to_titles.values())
    print(f"提取完成：共 {total} 篇，年份数 {len(year_to_titles)}，输出目录：{output_dir}")


if __name__ == "__main__":
    main()


