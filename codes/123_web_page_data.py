r"""
123_web_page_data.py  -  puts the tables of the simulator page into one file that a browser can read
----------------------------------------------------------------------------------------------------
Needs   : results\page_*.csv (119, 120)
Writes  : docs\data.js   (read by docs\index.html, the page on GitHub Pages; nothing is calculated here)

Run:  python 123_web_page_data.py            (a few seconds)
"""
import json

from paths import PROJECT_DIR

FILES = {"hourly": "page_hourly_all.csv", "daily": "page_daily_all.csv", "patterns": "page_patterns.csv",
         "split": "page_split.csv", "scores": "page_scores.csv", "when": "page_when.csv",
         "orders": "page_orders.csv", "price_miss": "page_price_miss.csv", "cost": "page_cost.csv"}


def main():
    tables = {k: (PROJECT_DIR / "results" / f).read_text(encoding="utf-8").strip() for k, f in FILES.items()}
    text = "// written by codes/123_web_page_data.py\nwindow.GM_CSV = " + json.dumps(tables, ensure_ascii=False) + ";\n"
    out = PROJECT_DIR / "docs" / "data.js"
    out.parent.mkdir(exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"Saved docs/data.js, {len(text) / 1e6:.1f} MB: " + ", ".join(f"{k} {t.count(chr(10))} rows" for k, t in tables.items()))


if __name__ == "__main__":
    main()
