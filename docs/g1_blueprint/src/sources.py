"""Write ../SOURCES.md: the chart numbers straight from facts.js, then the hand-kept list for everything written in prose.  Run: python3 sources.py"""
import os, subprocess
S = os.path.dirname(os.path.abspath(__file__))
js = "globalThis.window={};require(%r);let o='';for(const c of window.CHARTS){o+=`### ${c.title}\\nSource: ${c.src}\\n\\n| Row | ${c.series.join(' | ')} |\\n|---|${c.series.map(()=>'---|').join('')}\\n`;for(const [n,v] of c.rows)o+=`| ${n} | ${v.map(x=>Array.isArray(x)?x.join('/'):x+(c.unit||'')).join(' | ')} |\\n`;o+='\\n';}process.stdout.write(o)" % os.path.join(S, "facts.js")
charts = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout
prose = open(os.path.join(S, "sources_prose.md")).read()
open(os.path.join(S, "..", "SOURCES.md"), "w").write("# Where every figure on the page comes from\n\nPaths are relative to `virtual-matrix-sandbox/`. Numbers as of 2026-12-23.\n\n## Charts\n\n" + charts + prose)
print("SOURCES.md written")
