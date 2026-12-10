"""Write references.tex (thebibliography, numbered in order of first citation in main.tex) from ../refs.py."""
import re, sys
from pathlib import Path
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent)); from refs import REFS
order = []
for grp in re.findall(r'\\cite[pt]?\{([^}]*)\}', (H / 'main.tex').read_text()):
    for k in grp.split(','):
        k = k.strip()
        if k not in order: order.append(k)
missing = [k for k in order if k not in REFS]; assert not missing, missing
def tex(s):
    s = s.replace('&', r'\&').replace('%', r'\%').replace('_', r'\_')
    return re.sub(r'(https?://[^\s()]+?)(?=[.,]?(?:\s|\)|$))', lambda m: r'\url{' + m.group(1).replace(r'\_', '_').replace(r'\%', '%') + '}', s)
out = [r'\begin{thebibliography}{99}', r'\small']
out += [rf'\bibitem{{{k}}} {tex(REFS[k])}' for k in order]
out.append(r'\end{thebibliography}')
(H / 'references.tex').write_text('\n'.join(out) + '\n'); print(len(order), 'references; unused:', [k for k in REFS if k not in order])
