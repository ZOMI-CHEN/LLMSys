"""python3 labs/evidence.py — redraw selected published table rows as labeled dot plots."""
from pathlib import Path

out=Path(__file__).resolve().parent.parent/'images'
def chart(name, title, labels, rows):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="730" height="292" viewBox="0 0 730 292" font-family="Helvetica, sans-serif" fill="#203948" font-size="16">',
         f'<title>{title}</title><rect width="730" height="292" rx="14" fill="#f6f9fa"/>']
    def text(x,y,v,extra=''):
        svg.append(f'<text x="{x}" y="{y}" {extra}>{v}</text>')
    colors=['#375f9e','#067c6d']
    text(20,32,title,'font-weight="bold" font-size="19"')
    for x,c,label in zip([24,344],colors,labels):
        svg.append(f'<circle cx="{x}" cy="61" r="6" fill="{c}"/>')
        text(x+15,67,label)
    for i,(metric,a,b,lo,hi) in enumerate(rows):
        y=108+i*62
        text(20,y+5,metric,'font-weight="bold"')
        svg.append(f'<path d="M160 {y}h345" stroke="#b7c8d0" stroke-width="2"/>')
        for v,x in [(lo,160),(hi,505)]:
            text(x,y+23,v,'text-anchor="middle" fill="#526676" font-size="14"')
        for j,v in enumerate([a,b]):
            x=160+345*(v-lo)/(hi-lo)
            svg.append(f'<circle cx="{x}" cy="{y}" r="7" fill="{colors[j]}" stroke="white"/>')
            text(593+108*j,y+6,f'{v:,}',f'text-anchor="end" font-weight="bold" fill="{colors[j]}" font-size="19"')
    (out/(name+'.svg')).write_text('\n'.join(svg+['</svg>']))
# Bai et al., arXiv:2511.21631v2 table 12. Wang et al., arXiv:2409.12191v2 table 7.
chart('deepstack-scores','Qwen3-VL  ·  15B-A2B  /  200B tokens',['Baseline','DeepStack'],
      [('InfoVQA',71.9,74.2,70,76),('DocVQA',89.5,91.1,88,94),('TVQA',80.6,80.5,80,81)])
chart('resolution-scores','Qwen2-VL-7B  ·  Image token budget',['Fixed','Dynamic'],
      [('Avg. tokens',3136,1924,0,3500),('OCRBench',786,866,700,900),('InfoVQA val',77.27,75.89,74,78)])
