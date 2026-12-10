#!/usr/bin/env python3
"""
Сбор реальных имён файлов для датасета (ML Final Project, Group: Anel, Balzhan, Azizkhan).

Скрипт НЕ читает содержимое файлов, только имена и путь к папке.
Персональные данные (ИИН, телефоны, email, указанные имена) маскируются.

Запуск (только стандартная библиотека Python 3.8+):
    python collect_filenames.py --contributor anel
    python collect_filenames.py --contributor anel --dirs "D:/Work" "C:/Users/me/Desktop"
    python collect_filenames.py --contributor anel --mask-names Анель Anel Бахтыгереева Bakhtygereyeva

Результат:
    filenames_<contributor>.csv  — по одной строке на файл (сам датасет)
    folders_<contributor>.csv    — дерево папок (пригодится для целевых структур)
"""

import argparse
import csv
import hashlib
import os
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------- настройки --

SKIP_DIRS = {
    # системное и мусор от разработки — это не "документы пользователя"
    ".git", ".svn", ".idea", ".vscode", "__pycache__", "node_modules", "venv",
    ".venv", "env", "site-packages", "dist", "build", ".gradle", ".dart_tool",
    "appdata", "library", "application data", "$recycle.bin", "system volume information",
    "windows", "program files", "program files (x86)", "programdata", ".cache",
    ".ipynb_checkpoints", "anaconda3", "miniconda3", ".npm", ".nuget", "pods",
}
SKIP_FILES = {"desktop.ini", "thumbs.db", ".ds_store", "icon\r"}
SKIP_EXT = {".tmp", ".lnk", ".crdownload", ".part", ".pyc", ".dll", ".sys", ".log"}

MAX_FILES_PER_DIR = 300  # чтобы одна папка с 5000 фото не забила датасет

KZ_LETTERS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
# частые транслит-слова и куски, по которым видно транслит (а не английский)
TRANSLIT_HINTS = [
    "spravka", "zayavlen", "zaiavlen", "udostover", "dogovor", "pasport", "svidetel",
    "diplom", "prilozhen", "otchet", "otchyot", "doverennost", "rezyume", "anketa",
    "kvitanc", "chek", "raspiska", "akt", "schet", "vypiska", "dohod", "zarplat",
    "rabot", "ucheb", "lekc", "lekts", "zadani", "kursov", "ekzamen", "praktik",
    "anyqtama", "anyktama", "kuälik", "kualik", "otinish", "otinish", "shart",
    "zh", "kh", "sh", "ch", "ya", "yu", "iya", "ost", "ovka", "enie", "aniye",
]
EN_WORDS = {
    "scan", "img", "image", "photo", "screenshot", "final", "copy", "new", "draft",
    "report", "lab", "lecture", "homework", "assignment", "project", "resume", "cv",
    "invoice", "ticket", "receipt", "contract", "passport", "id", "document", "doc",
    "file", "presentation", "slides", "notes", "task", "exam", "quiz", "version",
    "v", "the", "and", "of", "for", "to", "in", "on", "with", "untitled", "download",
}

MONTHS = r"(янв|фев|мар|апр|мая|май|июн|июл|авг|сен|окт|ноя|дек|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
DATE_RE = re.compile(
    r"(?<!\d)("
    r"(19|20)\d{2}[-_.](0?[1-9]|1[0-2])[-_.](0?[1-9]|[12]\d|3[01])"   # 2025-03-12
    r"|(0?[1-9]|[12]\d|3[01])[-_.](0?[1-9]|1[0-2])[-_.]((19|20)?\d{2})"  # 12.03.2025 / 12.03.25
    r"|(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])"               # 20250312
    r"|(19|20)\d{2}"                                                   # 2025
    r")(?!\d)"
    rf"|{MONTHS}[a-zа-я]*",
    re.IGNORECASE,
)

# ------------------------------------------------------- анонимизация --------

IIN_RE = re.compile(r"(?<!\d)\d{12}(?!\d)")                       # ИИН / БИН
PHONE_RE = re.compile(r"(?<!\d)(\+?7|8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
CARD_RE = re.compile(r"(?<!\d)\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{4}(?!\d)")
LONG_NUM_RE = re.compile(r"(?<!\d)\d{9,}(?!\d)")                   # номера документов, счетов


def build_name_masker(names):
    names = [n for n in (names or []) if len(n) >= 3]
    if not names:
        return None
    pattern = "|".join(sorted((re.escape(n) for n in names), key=len, reverse=True))
    return re.compile(pattern, re.IGNORECASE)


def anonymize(text, name_re):
    text = EMAIL_RE.sub("<EMAIL>", text)
    text = CARD_RE.sub("<CARD>", text)
    text = IIN_RE.sub("<IIN>", text)
    text = PHONE_RE.sub("<PHONE>", text)
    text = LONG_NUM_RE.sub("<NUM>", text)
    if name_re:
        text = name_re.sub("<NAME>", text)
    return text

# ------------------------------------------------------------- признаки ------


def detect_language(stem):
    """ru / kz / en / translit / mixed / none (только цифры и символы)."""
    has_kz = any(ch in KZ_LETTERS for ch in stem)
    has_cyr = bool(re.search(r"[а-яёА-ЯЁ]", stem)) or has_kz
    latin_words = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", stem)]
    meaningful_latin = [w for w in latin_words if w not in EN_WORDS]

    if has_cyr and meaningful_latin:
        return "mixed"
    if has_cyr:
        return "kz" if has_kz else "ru"
    if not latin_words:
        return "none"
    if any(h in w for w in meaningful_latin for h in TRANSLIT_HINTS[:30]):
        return "translit"
    # слабые признаки транслита (zh, kh, sh, iya...) — только если слово не английское
    weak = sum(any(h in w for h in TRANSLIT_HINTS[30:]) for w in meaningful_latin)
    if meaningful_latin and weak >= max(1, len(meaningful_latin) // 2 + 1):
        return "translit"
    return "en"


def features(file_name):
    p = Path(file_name)
    ext = p.suffix.lower().lstrip(".") if p.suffix and len(p.suffix) <= 6 else ""
    stem = p.stem if ext else file_name
    stem = re.sub(r"<[A-Z]+>", "", stem)  # метки анонимизации не считаем частью имени
    return {
        "extension": ext,
        "language": detect_language(stem),
        "has_date": int(bool(DATE_RE.search(stem))),
        "has_number": int(bool(re.search(r"\d", stem))),
        "name_length": len(stem),
    }

# ------------------------------------------------------------- обход ---------


def default_dirs():
    home = Path.home()
    candidates = ["Downloads", "Desktop", "Documents", "Загрузки", "Рабочий стол", "Документы",
                  "OneDrive/Desktop", "OneDrive/Documents", "OneDrive/Документы"]
    return [home / c for c in candidates if (home / c).is_dir()]


def skip_dir(name):
    n = name.lower()
    return n in SKIP_DIRS or n.startswith(".") or n.startswith("~")


def walk(root, max_depth):
    root = Path(root)
    root_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).parts) - root_depth
        dirnames[:] = [d for d in dirnames if not skip_dir(d)]
        if depth >= max_depth:
            dirnames[:] = []
        kept = [f for f in filenames
                if f.lower() not in SKIP_FILES
                and not f.startswith((".", "~$"))
                and Path(f).suffix.lower() not in SKIP_EXT]
        yield Path(dirpath), dirnames, kept[:MAX_FILES_PER_DIR]


def main():
    ap = argparse.ArgumentParser(description="Сбор имён файлов для датасета")
    ap.add_argument("--contributor", required=True,
                    help="короткий ник того, чьи файлы (anel, balzhan, friend1...) — попадёт в id")
    ap.add_argument("--dirs", nargs="*", help="какие папки сканировать (по умолчанию Downloads/Desktop/Documents)")
    ap.add_argument("--mask-names", nargs="*", default=[],
                    help="имена/фамилии, которые заменить на <NAME> (в любом регистре)")
    ap.add_argument("--max-depth", type=int, default=6, help="глубина вложенности папок")
    ap.add_argument("--out", default=".", help="куда сохранить CSV")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # чтобы консоль Windows не падала на кириллице
    except Exception:
        pass

    dirs = [Path(d).expanduser() for d in args.dirs] if args.dirs else default_dirs()
    dirs = [d for d in dirs if d.is_dir()]
    if not dirs:
        sys.exit("Не нашла ни одной папки для сканирования, укажи их через --dirs")

    name_re = build_name_masker(args.mask_names)
    contributor = re.sub(r"\W+", "", args.contributor.lower()) or "user"

    file_rows, folder_rows, seen = [], [], set()
    for root in dirs:
        root_label = anonymize(root.name, name_re)
        for dirpath, subdirs, files in walk(root, args.max_depth):
            rel = dirpath.relative_to(root)
            rel_str = "/".join([root_label] + [anonymize(part, name_re) for part in rel.parts])
            folder_rows.append({"folder_path": rel_str,
                                "depth": len(rel.parts),
                                "n_files": len(files),
                                "n_subfolders": len(subdirs)})
            for f in files:
                clean = anonymize(f, name_re)
                key = (clean.lower(), rel_str.lower())
                if key in seen:  # одинаковые копии в одной папке
                    continue
                seen.add(key)
                row = {"file_name": clean, "original_folder": rel_str}
                row.update(features(clean))
                file_rows.append(row)

    # стабильный id: ник + короткий хэш (одинаковый при повторном запуске)
    for i, row in enumerate(file_rows, 1):
        h = hashlib.md5(f"{row['original_folder']}/{row['file_name']}".encode()).hexdigest()[:6]
        row_id = f"{contributor}_{i:05d}_{h}"
        file_rows[i - 1] = {"id": row_id, **row, "source": "real", "contributor": contributor,
                            "label": "", "labeled_by_1": "", "labeled_by_2": ""}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f_path = out / f"filenames_{contributor}.csv"
    d_path = out / f"folders_{contributor}.csv"

    # utf-8-sig — чтобы Excel нормально открыл кириллицу
    with open(f_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(file_rows[0].keys()) if file_rows else ["id"])
        w.writeheader()
        w.writerows(file_rows)
    with open(d_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["folder_path", "depth", "n_files", "n_subfolders"])
        w.writeheader()
        w.writerows(folder_rows)

    langs = {}
    for r in file_rows:
        langs[r["language"]] = langs.get(r["language"], 0) + 1
    print(f"Просканировано папок: {', '.join(str(d) for d in dirs)}")
    print(f"Файлов: {len(file_rows)}  |  папок: {len(folder_rows)}")
    print(f"Языки: {dict(sorted(langs.items(), key=lambda x: -x[1]))}")
    print(f"Сохранено: {f_path}  и  {d_path}")
    print("Перед отправкой открой CSV и пробегись глазами — вдруг остались имена или номера.")


if __name__ == "__main__":
    main()