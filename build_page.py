"""Build self-contained HTML files (data inlined) that open offline by double-clicking.
  personalized-pricing-simulation.html      model v2 (page/index.html + page/data.json)
  personalized-pricing-lab-v1.html          two-store lab model v1 (page/lab_v1.html + model/data.json)"""
import json, pathlib
root = pathlib.Path(__file__).parent

def build(page, data, out):
    html = (root / page).read_text(encoding="utf-8")
    d = json.loads((root / data).read_text(encoding="utf-8"))
    inline = "<script>window.__DATA__=" + json.dumps(d, separators=(",", ":")).replace("</", "<\\/") + "</script>\n<script>\n{"
    i = html.rindex("<script>\n{")
    (root / out).write_text(html[:i] + inline + html[i + len("<script>\n{"):], encoding="utf-8")
    print("wrote", out)

build("page/index.html", "page/data.json", "personalized-pricing-simulation.html")
build("page/lab_v1.html", "model/data.json", "personalized-pricing-lab-v1.html")
