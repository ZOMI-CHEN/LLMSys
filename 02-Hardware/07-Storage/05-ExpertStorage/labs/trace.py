"""Optional extraction from arXiv:2312.17238v1, p. 4 Fig. 1 (CC BY 4.0)."""
import json
from pathlib import Path
import sys
from pypdf import PdfReader

page = PdfReader(sys.argv[1]).pages[3]
a, b = [img.image.convert('RGB') for img in page.images]
assert a.size == (1105,139) and a.tobytes() == b.tobytes()
trace = []
for i in range(64):
    # Sample the center of each cell in the underlying heatmap, below PDF overlays.
    active = [e for e in range(8) if a.getpixel((int((i+.5)*a.width/64),
              int((e+.5)*a.height/8))) != (247,251,255)]
    assert len(active) == 2
    trace.append(active)
Path(__file__).with_name('mixtral.js').write_text(
    '// Eliseev & Mazur, arXiv:2312.17238v1 Fig. 1, CC BY 4.0. Active IDs only.\n'
    'const mixtral = '+json.dumps(trace)+';\n')
