"""Rebuild context-cost inputs, reproduce the RULER heatmap, and check chapter examples."""
from pathlib import Path
from math import comb, isclose
import json
import sys
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "scripts"))
from estimate_model_flops import backbone, estimate

# RULER v3, main results table, arithmetic mean over its 13 tasks.
scores = {
    "GPT-4": [96.6, 96.3, 95.2, 93.2, 87.0, 81.2],
    "Llama 3.1 70B": [96.5, 95.8, 95.4, 94.8, 88.4, 66.6],
    "Qwen2 72B": [96.9, 96.1, 94.9, 94.1, 79.8, 53.7],
}

def heatmap():
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 720 193",
                     style="background:white;font:16px system-ui,sans-serif;fill:#203542")
    for col, length in enumerate([4,8,16,32,64,128]):
        ET.SubElement(svg,"text",x=str(180+col*94),y="24",
                      attrib={"text-anchor":"middle"}).text = f"{length}K"
    for row,(name,values) in enumerate(scores.items()):
        y=38+row*49
        ET.SubElement(svg,"text",x="5",y=str(y+27)).text=name
        for col,value in enumerate(values):
            x=136+94*col
            tone=(value-50)/50
            color="#%02x%02x%02x" % tuple(round(hi-tone*(hi-lo)) for hi,lo in
                                        [(251,117),(242,201),(226,186)])
            ET.SubElement(svg,"rect",x=str(x),y=str(y),width="89",height="44",rx="4",fill=color)
            ET.SubElement(svg,"text",x=str(x+44),y=str(y+27),
                          attrib={"text-anchor":"middle"}).text=f"{value:.1f}"
    ET.ElementTree(svg).write(HERE.parent/"images"/"ruler.svg",encoding="utf-8")

def needle_heatmap():
    """Replot the original GPT-4 128K single-needle sweep, one score per cell."""
    records = json.loads((HERE / "niah-scores.json").read_text())
    lengths = sorted({r["token_limit"] for r in records})
    depths = sorted({r["depth_percent"] for r in records})
    by_cell = {(r["token_limit"], r["depth_percent"]): r["score"] for r in records}
    assert len(records) == len(by_cell) == len(lengths) * len(depths) == 225
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox="0 0 830 476",
                     style="background:white;font:14px system-ui,sans-serif;fill:#203542")
    def label(x, y, value, anchor="middle"):
        ET.SubElement(svg, "text", x=str(x), y=str(y),
                      attrib={"text-anchor": anchor}).text = value
    label(410, 21, "输入长度（千 token，标签取近似值）")
    label(10, 50, "深度", "start")
    for j, length in enumerate(lengths):
        label(90 + 50*j, 50, f"{length/1000:.1f}")
    colors = {1:"#f4ba94", 3:"#f2d4ab", 5:"#f5e6b4", 7:"#d1e5c8", 10:"#9cd3c5"}
    for i, depth in enumerate(depths):
        y = 60 + 27*i
        label(48, y+17, f"{depth}%", "end")
        for j, length in enumerate(lengths):
            score = by_cell[length, depth]
            x = 66 + 50*j
            ET.SubElement(svg, "rect", x=str(x), y=str(y), width="48", height="25",
                          fill=colors[score], rx="2")
            label(x+24, y+17, str(score))
    ET.ElementTree(svg).write(HERE.parent/"images"/"niah-scores.svg", encoding="utf-8")



def prefill_costs():
    rows={}
    for model in ("dense","moe"):
        c=backbone(model)
        rows[model]={}
        for length in (32,128,256,1024):
            if length*1024<=c["context_length"]:
                result=estimate(c,"prefill",length*1024,logits="last")
                rows[model][length]=round(result["total_flops"]/1e15,4)
    (HERE/"prefill-cost.js").write_text("const prefillPF = "+json.dumps(rows)+";\n")
    return rows

if __name__=="__main__":
    heatmap()
    needle_heatmap()
    print("Prefill partial PFLOPs", prefill_costs())
    print("16 candidates, 5 correct, k=4:",1-comb(11,4)/comb(16,4),comb(5,4)/comb(16,4))
    assert isclose(.98**50,.36416968,rel_tol=1e-7)
    assert isclose((1-(1-.98)**2)**50,.98019475,rel_tol=1e-6)

