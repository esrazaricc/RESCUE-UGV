#!/usr/bin/env python3
"""Teslim paketlerinde mutlak yol temizligi.

  python abs_paths.py strip <klasor> [<klasor> ...]   metin dosyalarindaki mutlak yollari goreliye cevirir
  python abs_paths.py check <klasor_veya_zip> ...      mutlak yol kalip kalmadigini denetler (cikis 1 = bulundu)

strip: '<klasorun mutlak yolu>/' -> '' (klasore goreli), '<ortak calisma klasoru>/' -> '$RESCUE_WORKSPACE/'.
strip yalniz veri/rapor metinlerini (.json .jsonl .yaml .yml .md .csv .txt .log) isler; kod (.py .sh) elle
duzeltilir, check ise kodu da denetler. Ikili dosyalara dokunulmaz.
check: /home/<kullanici>, /mnt/<surucu>/, /root/, C:\\Users kaliplari aranir (zip icindeki dosyalar dahil).
"""
import re
import sys
import zipfile
from pathlib import Path

TEXT = {".json", ".jsonl", ".yaml", ".yml", ".md", ".csv", ".txt", ".log", ".sh", ".py"}
PROJECT = Path(__file__).resolve().parent.parent
SELF = Path(__file__).name                               # desen tanimlari kendisinde: denetimden haric
PATTERN = re.compile(r"(/home/[A-Za-z0-9_.-]+/|/mnt/[a-z]/|/root/|[A-Za-z]:\\\\?Users\\\\?)")


def strip(folder):
    folder = Path(folder).resolve()
    workspace = str(folder.parent) + "/"
    n = 0
    for p in folder.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in TEXT - {".py", ".sh"} or "venv" in p.parts:
            continue
        try:
            s = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        t = s
        for root in (str(folder), str(PROJECT)):          # paket kopyasi ya da kaynak proje koku -> goreli
            t = t.replace(root + "/", "").replace(root, ".")
        for ws in (workspace, str(PROJECT.parent) + "/"):
            t = t.replace(ws, "$RESCUE_WORKSPACE/")
        if t != s:
            p.write_text(t, encoding="utf-8")
            n += 1
    print(f"{folder.name}: {n} dosya duzeltildi")


def check(target):
    target = Path(target)
    hits = []
    if target.suffix == ".zip":
        with zipfile.ZipFile(target) as z:
            for n in z.namelist():
                if Path(n).suffix.lower() in TEXT and Path(n).name != SELF:
                    s = z.read(n).decode("utf-8", "ignore")
                    hits += [(n, m.group(0)) for m in PATTERN.finditer(s)]
    else:
        for p in target.rglob("*"):
            if p.is_file() and p.suffix.lower() in TEXT and "venv" not in p.parts and p.name != SELF:
                s = p.read_text(encoding="utf-8", errors="ignore")
                hits += [(str(p.relative_to(target)), m.group(0)) for m in PATTERN.finditer(s)]
    files = sorted({h[0] for h in hits})
    print(f"{target.name}: {len(hits)} mutlak yol, {len(files)} dosyada")
    for f in files[:30]:
        print("  ", f)
    return 1 if hits else 0


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "strip":
        for a in args:
            strip(a)
    else:
        sys.exit(max(check(a) for a in args))
