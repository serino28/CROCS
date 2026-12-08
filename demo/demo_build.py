"""Standalone copy of the demo for any static host (GitHub Pages, a university page, a Hugging Face static Space):
index.html with the full HTML skeleton (doctype, charset, viewport) around demo/index.html, plus the data: models.json
and, for each model it lists, <model>/index.json and <model>/shard_XX.json. Also writes .nojekyll (GitHub Pages: serve
the files as they are). The data files are copied, never printed.

    python demo/demo_build.py --out <site folder>                 # data from <results>/r2/mech_demo/<model>/site
    python demo/demo_build.py --data <folder> --out <site folder> # data from a folder with models.json + one folder per model
    python demo/demo_build.py --page-only --out <site folder>     # only index.html (the data already in place)
"""
import argparse
import glob
import json
import os
import shutil

import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "..", "experiments"))
from paths import RESULTS  # noqa: E402

LABELS = {"llama1b": "Llama-1B", "qwen3b": "Qwen-3B", "llama8b": "Llama-8B", "qwen72b": "Qwen-72B"}


def data_from_results(tmp):
    """models.json + one folder per model, from the reduced demo data of every model that has it"""
    models = []
    for key, label in LABELS.items():
        site = f"{RESULTS}/r2/mech_demo/{key}/site"
        if os.path.isfile(f"{site}/index.json"):
            shutil.copytree(site, f"{tmp}/{key}", dirs_exist_ok=True)
            models.append([key, label])
    assert models, f"no demo data under {RESULTS}/r2/mech_demo/*/site (run mech_demo.py and mech_demo_reduce.py)"
    json.dump(models, open(f"{tmp}/models.json", "w"))
    return tmp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--page-only", action="store_true")
    a = ap.parse_args()
    if not a.page_only and not a.data:
        a.data = data_from_results(os.path.join(a.out, "_data_tmp"))
    os.makedirs(f"{a.out}/data", exist_ok=True)
    page = open(os.path.join(ROOT, "index.html"), encoding="utf-8").read()
    k = page.index('<div class="wrap">')                    # title, metas, fonts and styles go in the head
    head, body = page[:k].replace('<meta name="claude:viewport-fit-sides" content="cover">\n', ""), page[k:]
    open(f"{a.out}/index.html", "w", encoding="utf-8").write(
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        + head + "</head>\n<body>\n" + body + "</body>\n</html>\n")
    open(f"{a.out}/.nojekyll", "w").close()
    if a.page_only:
        print(f"ok | {a.out} | index.html only")
        return
    models = json.load(open(f"{a.data}/models.json"))
    shutil.copy(f"{a.data}/models.json", f"{a.out}/data/")
    n = 0
    for key, _ in models:
        files = sorted(glob.glob(f"{a.data}/{key}/index.json") + glob.glob(f"{a.data}/{key}/shard_*.json"))
        assert files and files[0].endswith("index.json"), f"no index.json for {key}"
        os.makedirs(f"{a.out}/data/{key}", exist_ok=True)
        for f in files:
            shutil.copy(f, f"{a.out}/data/{key}/")
        n += len(files)
    if a.data.endswith("_data_tmp"):
        shutil.rmtree(a.data)
    print(f"ok | {a.out} | index.html, .nojekyll, models.json + {n} data files for {[k for k, _ in models]}")


if __name__ == "__main__":
    main()
