"""
Writes reports/report.html: one self-contained page (no internet, no extra packages)
showing every check that ran, its status, time, failure reason and printed output.
"""
import html
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from src import config

COLOURS = {"PASS": "#1a7f37", "FAIL": "#cf222e", "ERROR": "#9a6700"}


def _row(r: dict) -> str:
    colour = COLOURS[r["status"]]
    body = ""
    if r["detail"]:
        body += f'<div class="label">Why it failed</div><pre class="fail">{html.escape(r["detail"])}</pre>'
    if r["output"].strip():
        body += f'<div class="label">Output</div><pre>{html.escape(r["output"].strip())}</pre>'
    summary = (
        f'<span class="badge" style="background:{colour}">{r["status"]}</span>'
        f'<span class="name">{html.escape(r["name"])}</span>'
        f'<span class="doc">{html.escape(r["doc"])}</span>'
        f'<span class="time">{r["seconds"]:.1f}s</span>'
    )
    if not body:
        return f'<div class="check">{summary}</div>'
    is_open = " open" if r["status"] != "PASS" else ""
    return f'<details class="check"{is_open}><summary>{summary}</summary>{body}</details>'


def write_html_report(results: list[dict], path: Path) -> Path:
    passed = sum(r["status"] == "PASS" for r in results)
    failed = len(results) - passed
    total_s = sum(r["seconds"] for r in results)

    layers = defaultdict(list)
    for r in results:
        layers[r["layer"]].append(r)
    sections = ""
    for layer, rows in layers.items():
        ok = sum(r["status"] == "PASS" for r in rows)
        sections += (
            f'<h2>{html.escape(layer)} <span class="count">{ok}/{len(rows)} passed</span></h2>'
            + "".join(_row(r) for r in rows)
        )

    settings = {
        "App model": config.APP_MODEL,
        "Judge model": config.JUDGE_MODEL,
        "Embedding model": config.EMBED_MODEL,
        "Metric threshold": config.METRIC_THRESHOLD,
        "Max latency": f"{config.MAX_LATENCY_SECONDS}s",
        "Judge cases (EVAL_LIMIT)": config.EVAL_LIMIT or "all",
    }
    settings_html = "".join(f"<div><span>{k}</span><b>{html.escape(str(v))}</b></div>" for k, v in settings.items())
    verdict, verdict_colour = ("All checks passed", COLOURS["PASS"]) if failed == 0 else (f"{failed} check(s) failed", COLOURS["FAIL"])

    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLM test report</title>
<style>
  body {{ font: 15px/1.5 -apple-system, system-ui, sans-serif; color: #1f2328; background: #f6f8fa; margin: 0; }}
  main {{ max-width: 1000px; margin: 0 auto; padding: 32px 20px; }}
  h1 {{ margin: 0 0 4px; font-size: 26px; }}
  .sub {{ color: #59636e; margin-bottom: 24px; }}
  .verdict {{ color: #fff; padding: 14px 18px; border-radius: 8px; font-size: 18px; font-weight: 600; }}
  .stats {{ display: flex; gap: 12px; margin: 16px 0; }}
  .stat {{ flex: 1; background: #fff; border: 1px solid #d1d9e0; border-radius: 8px; padding: 12px 16px; }}
  .stat b {{ display: block; font-size: 24px; }}
  .settings {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 4px 24px;
               background: #fff; border: 1px solid #d1d9e0; border-radius: 8px; padding: 12px 16px; font-size: 14px; }}
  .settings div {{ display: flex; justify-content: space-between; }}
  .settings span {{ color: #59636e; }}
  h2 {{ margin: 32px 0 10px; font-size: 19px; }}
  .count {{ color: #59636e; font-weight: 400; font-size: 15px; margin-left: 8px; }}
  .check {{ background: #fff; border: 1px solid #d1d9e0; border-radius: 8px; margin-bottom: 8px; padding: 10px 14px; }}
  summary {{ cursor: pointer; list-style: none; }}
  summary::-webkit-details-marker {{ display: none; }}
  summary, div.check {{ display: flex; align-items: center; gap: 12px; }}
  details.check summary::after {{ content: "▸"; color: #59636e; }}
  details[open].check summary::after {{ content: "▾"; }}
  .badge {{ color: #fff; font-size: 12px; font-weight: 700; padding: 2px 8px; border-radius: 4px; min-width: 44px; text-align: center; }}
  .name {{ font-family: ui-monospace, Menlo, monospace; font-weight: 600; }}
  .doc {{ color: #59636e; flex: 1; font-size: 14px; }}
  .time {{ color: #59636e; font-variant-numeric: tabular-nums; }}
  .label {{ font-size: 12px; font-weight: 600; color: #59636e; text-transform: uppercase; margin: 12px 0 4px; }}
  pre {{ background: #f6f8fa; border-radius: 6px; padding: 10px 12px; overflow-x: auto; white-space: pre-wrap; margin: 0; font-size: 13px; }}
  pre.fail {{ background: #ffebe9; }}
</style></head>
<body><main>
  <h1>LLM test report</h1>
  <div class="sub">Generated {datetime.now():%Y-%m-%d %H:%M:%S}</div>
  <div class="verdict" style="background:{verdict_colour}">{verdict}</div>
  <div class="stats">
    <div class="stat">Passed<b style="color:{COLOURS['PASS']}">{passed}</b></div>
    <div class="stat">Failed<b style="color:{COLOURS['FAIL'] if failed else 'inherit'}">{failed}</b></div>
    <div class="stat">Total time<b>{total_s:.1f}s</b></div>
  </div>
  <div class="settings">{settings_html}</div>
  {sections}
</main></body></html>
"""
    path.parent.mkdir(exist_ok=True)
    path.write_text(page)
    return path
