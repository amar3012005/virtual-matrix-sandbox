"""Rebuild ../index.html (one self-contained file) from page.html + the .js files next to it.  Run: python3 build.py
The window.RESULTS block (between the RESULTS markers) already in ../index.html is kept, so a hand-filled result survives a rebuild."""
import os, re
S = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(S, "..", "index.html")
page = open(os.path.join(S, "page.html")).read()
pat = re.compile(r"<!-- RESULTS:BEGIN -->.*?<!-- RESULTS:END -->", re.S)
if os.path.exists(OUT):
    cur = open(OUT).read(); old = pat.search(cur)
    if old: page = pat.sub(lambda _: old.group(0), page, count=1)
    else: assert 'status: "done"' not in cur.split("<style>")[0], "index.html holds a filled result in the old format: move it by hand first"
for name in ["three.min.js", "g1_data.js", "facts.js", "app.js"]:
    js = open(os.path.join(S, name)).read().replace("</script", "<\\/script")
    tag = '<script src="%s"></script>' % name
    assert tag in page, name
    page = page.replace(tag, "<script>\n" + js + "\n</script>")
open(OUT, "w").write(page)
print("index.html", round(len(page.encode()) / 1e6, 2), "MB")
