#!/usr/bin/env python3
"""Rebuild the offline reference-model sensitivity lab and its coverage figure."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'scripts'))
from verify_model_params import backbone, evaluate

COLORS = ('#1D629A', '#167561', '#9A4C2D', '#734A94', '#475569')
TOKENS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
MILLION = 10**6
BILLION = 10**9


def series(label, values, dashed=False):
    return {'label': label, 'values': list(values), 'dashed': dashed}


def intensity(rows, hidden, inner, weight_bytes):
    """Ideal HBM traffic: BF16 input/output, independently sized weights."""
    traffic = 2 * (rows * hidden + rows * inner) + weight_bytes * hidden * inner
    return 2 * rows * hidden * inner / traffic


def coverage(tokens, experts, top_k):
    return experts * (1 - (1 - top_k / experts) ** tokens)


def roundtrip_mb(tokens, top_k, hidden, remote_share):
    return 2 * tokens * top_k * hidden * 2 * remote_share / MILLION


def lookup_case(tables, rows, width, hidden):
    return (2 * tables * rows * width / BILLION, 2 * tables * width,
            2 * tables * width * hidden / MILLION)


def load_experiments():
    dense = backbone('dense')
    moe = backbone('moe')
    for cfg, expected in ((dense, (50416609280, 50416609280, 130416609280)),
                          (moe, (501384950784, 39340422144, 581384950784))):
        counts = evaluate(cfg)
        assert cfg['model_spec_version'] == '1.2'
        actual = tuple(counts[key] for key in (
            'backbone_params_including_ngram_projection',
            'nominal_active_backbone_params', 'known_base_params'))
        assert actual == expected, (cfg['name'], actual)
        assert counts['ngram']['lookup_elements_per_token'] == 2048

    dense_width = dense['ffn']['intermediate_size']
    experts = moe['ffn']['routed_experts']
    k = moe['ffn']['top_k']
    expert_width = moe['ffn']['expert_intermediate_size']
    dense_hidden = dense['hidden_size']
    moe_hidden = moe['hidden_size']
    assert (experts, k, moe_hidden) == (256, 16, 6144)
    matrix = {
        'title': '矩阵乘与权重复用', 'x': '矩阵输入行数 M',
        'y': 'FLOP/byte', 'samples': TOKENS, 'default': TOKENS.index(32),
        'note': '输入与输出用 BF16。权重 1 B/元素只改变理想读权重字节数。虚线采用抽象设备 1.5 PFLOP/s、3 TB/s，分界为 500 FLOP/byte。',
        'series': [
            series(label, (intensity(t, h, n, b) for t in TOKENS), b == 1)
            for label, h, n, b in (
                ('Dense · BF16 权重', dense_hidden, dense_width, 2),
                ('Dense · 1 B 权重', dense_hidden, dense_width, 1),
                ('单专家 · BF16 权重', moe_hidden, expert_width, 2),
                ('单专家 · 1 B 权重', moe_hidden, expert_width, 1))]
            + [series('Roofline 分界', [500] * len(TOKENS), True)]}
    selected = {
        'title': '专家覆盖', 'x': '该层 token 数 T', 'y': '期望覆盖专家数',
        'samples': TOKENS, 'default': TOKENS.index(32), 'max': experts,
        'note': '专家池固定为 256。每个 token 独立、均匀地选择互不重复的专家。共享专家另计。',
        'series': [series(f'Top-{top}', (coverage(t, experts, top) for t in TOKENS))
                   for top in (k // 2, k, k * 2)]}
    traffic = {
        'title': 'MoE 往返跨域流量', 'x': '该层 token 数 T', 'y': '有效载荷 / MB',
        'samples': TOKENS, 'default': TOKENS.index(256),
        'note': 'BF16 激活，逐专家发送与返回。实线为 12.5% 跨域，虚线为 50%。按通信组汇总，不含元数据、压缩或目的端去重。',
        'series': [series(f'Top-{top} · {share:.1%} 跨域',
                          (roundtrip_mb(t, top, moe_hidden, share) for t in TOKENS),
                          share == .5) for top in (k, k // 2) for share in (.125, .5)]}
    table_params = evaluate(dense)['ngram']['table_params']
    tables, width = 4, 512
    rows = table_params // (tables * width)
    multiples = (1, 2, 4, 8)
    cases = {
        '表行数扩展': [lookup_case(tables, rows * m, width, dense_hidden) for m in multiples],
        '表行宽扩展': [lookup_case(tables, rows, width * m, dense_hidden) for m in multiples]}
    lookup = {}
    for index, (key, title, unit) in enumerate((
            ('capacity', '整表容量', 'GB'), ('bytes', '每 token 查表量', 'bytes/token'),
            ('projection', '每 token 融合投影', 'MFLOP/token'))):
        lookup[key] = {
            'title': title, 'x': '扩展倍数', 'y': unit,
            'samples': [f'{m}×' for m in multiples], 'default': 1,
            'note': '四张 BF16 表，每个 token 每表查一行。保持Backbone隐藏宽度 6144，按相同规则增减融合投影输入维度。重合曲线表示两种改法在该指标上结果一致。',
            'series': [series(label, (values[index] for values in points), dashed)
                       for dashed, (label, points) in zip((False, True), cases.items())]}
    assert rows == 39_062_500
    assert lookup_case(tables, rows, width, dense_hidden) == (160, 4096, 25.165824)
    assert roundtrip_mb(256, k, moe_hidden, .125) == 12.582912
    assert roundtrip_mb(256, k, moe_hidden, .5) == 50.331648
    assert abs(coverage(32, experts, k) - 223.54207068748792) < 1e-10
    assert abs(intensity(32, dense_hidden, dense_width, 1) - 63.20987654320987) < 1e-10
    return {'gemm': {'default': matrix}, 'coverage': {'default': selected},
            'traffic': {'default': traffic}, 'lookup': lookup}


def coverage_svg(chart):
    width, height = 716, 295
    left, top, right, bottom = 56, 35, 697, 238
    samples = chart['samples']
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="期望覆盖的专家数随 token 数增加">',
        '<rect width="100%" height="100%" fill="#fff"/>',
        '<g font-family="Helvetica, Arial, sans-serif" font-size="14" fill="#263345">']
    for tick in (0, 64, 128, 192, 256):
        y = bottom - (bottom - top) * tick / 256
        parts.append(f'<path d="M{left} {y}H{right}" stroke="#dae2e9"/>')
        parts.append(f'<text x="{left-9}" y="{y+5}" text-anchor="end">{tick}</text>')
    for index, sample in enumerate(samples):
        x = left + (right - left) * index / (len(samples) - 1)
        parts.append(f'<text x="{x}" y="{bottom+20}" text-anchor="middle">{sample}</text>')
    parts.append(f'<text x="{left}" y="19">期望覆盖专家数</text>')
    parts.append(f'<text x="{(left+right)/2}" y="282" text-anchor="middle">每层 token 数</text>')
    for i, row in enumerate(chart['series']):
        points = [(left + (right - left) * j / (len(samples) - 1),
                   bottom - (bottom - top) * value / 256)
                  for j, value in enumerate(row['values'])]
        coords = ' '.join(f'{x:.2f},{y:.2f}' for x, y in points)
        color = COLORS[i]
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.6"/>')
        for x, y in points:
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.5" fill="{color}"/>')
        x = 410 + i * 95
        parts.append(f'<path d="M{x} 14h18" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{x+23}" y="19">{row["label"]}</text>')
    return '\n'.join([*parts, '</g></svg>']) + '\n'


HTML = r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>参考模型结构算例</title>
<style>
* { box-sizing:border-box; }
body { margin:0; color:#243447; background:#fff; font:15px/1.5 system-ui,sans-serif; }
main { border:1px solid #d7e0ea; border-radius:8px; padding:12px 16px; }
.controls { display:flex; flex-wrap:wrap; gap:10px 20px; align-items:center; }
select { color:inherit; font:inherit; border:1px solid #8699af; border-radius:4px; padding:4px; background:white; }
p { margin:8px 0; }
svg { width:100%; height:auto; display:block; }
.seek { display:grid; grid-template-columns:auto 1fr; gap:14px; align-items:center; }
input { min-width:0; width:100%; accent-color:#1D629A; }
table { width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; }
th, td { padding:4px 8px; border-top:1px solid #d7e0ea; text-align:left; }
td:last-child, th:last-child { text-align:right; }
.swatch { display:inline-block; width:18px; border-top:3px solid; margin-right:8px; vertical-align:middle; }
@media (max-width:430px) { main { padding:8px; } body { font-size:13px; } }
</style>
<main>
<div class="controls">
  <label>实验
    <select id="experiment">
      <option value="gemm">矩阵乘与权重复用</option>
      <option value="coverage">专家覆盖</option>
      <option value="traffic">MoE 往返跨域流量</option>
      <option value="lookup">N-gram 查表</option>
    </select>
  </label>
  <label id="metric-control" hidden>指标
    <select id="metric">
      <option value="capacity">整表容量</option>
      <option value="bytes">每 token 查表量</option>
      <option value="projection">每 token 融合投影</option>
    </select>
  </label>
</div>
<p id="note"></p>
<svg id="chart" viewBox="0 0 720 270" role="img" aria-labelledby="chart-title">
 <title id="chart-title"></title><g id="plot"></g>
</svg>
<div class="seek">
  <label for="point" id="point-label"></label>
  <input type="range" min="0" step="1" id="point">
</div>
<table>
  <thead><tr><th scope="col">配置</th><th scope="col" id="unit"></th></tr></thead>
  <tbody id="readout" aria-live="polite"></tbody>
</table>
</main>
<script>
const labs = __DATA__;
const colors = __COLORS__;
const select = id => document.getElementById(id);
const experiment = select('experiment');
const metric = select('metric');
const slider = select('point');
const initial = new URLSearchParams(location.search).get('experiment');
if (Object.hasOwn(labs, initial)) experiment.value = initial;
const initialMetric = new URLSearchParams(location.search).get('metric');
if (Object.hasOwn(labs.lookup, initialMetric)) metric.value = initialMetric;
const fmt = new Intl.NumberFormat('zh-CN', {maximumFractionDigits: 3});
let lab;

function draw() {
    const selected = Number(slider.value);
    const {samples, series} = lab;
    const ceiling = lab.max ?? Math.max(...series.flatMap(row => row.values));
    const step = lab.max ? ceiling / 4 : 10 ** Math.floor(Math.log10(ceiling / 4));
    const grid = lab.max ? step : Math.ceil(ceiling / (step * 4)) * step;
    const max = grid * 4;
    const px = i => 66 + i * 634 / (samples.length - 1);
    const py = v => 216 - v / max * 180;
    const parts = [];
    for (let i = 0; i <= 4; i++) {
        const tick = i * grid;
        const y = py(tick);
        parts.push('<path d="M66 ' + y + 'H700" stroke="#dbe4eb"/>');
        parts.push('<text x="59" y="' + (y+4) + '" text-anchor="end">' + fmt.format(tick) + '</text>');
    }
    samples.forEach((sample, i) => {
        parts.push('<text x="' + px(i) + '" y="235" text-anchor="middle">' + sample + '</text>');
    });
    parts.push('<text x="66" y="18">' + lab.y + '</text>');
    parts.push('<text x="383" y="259" text-anchor="middle">' + lab.x + '（离散档位）</text>');
    parts.push('<path d="M'+px(selected)+' 36V216" stroke="#697b8d" stroke-dasharray="3 4"/>');
    const rows = [];
    series.forEach((row, i) => {
        const color = colors[i];
        const coords = row.values.map((v,j) => px(j)+','+py(v)).join(' ');
        const dash = row.dashed ? ' stroke-dasharray="8 5"' : '';
        parts.push('<polyline points="'+coords+'" stroke="'+color+'" stroke-width="2.6" fill="none"'+dash+'/>');
        row.values.forEach((v,j) => {
            parts.push('<circle cx="'+px(j)+'" cy="'+py(v)+'" r="'+(j===selected?5:2.5)+'" fill="'+color+'"><title>'+row.label+' · '+samples[j]+' · '+fmt.format(v)+'</title></circle>');
        });
        const swatch = '<span class="swatch" style="border-color:'+color+';border-top-style:'+(row.dashed?'dashed':'solid')+'"></span>';
        rows.push('<tr><td>'+swatch+row.label+'</td><td>'+fmt.format(row.values[selected])+'</td></tr>');
    });
    select('plot').innerHTML = '<g fill="#243447" font-size="14" font-family="system-ui">'+parts.join('')+'</g>';
    select('unit').textContent = lab.y;
    select('point-label').textContent = lab.x + ' · ' + samples[selected];
    slider.setAttribute('aria-valuetext', String(samples[selected]));
    select('readout').innerHTML = rows.join('');
}
function change() {
    const lookup = experiment.value === 'lookup';
    select('metric-control').hidden = !lookup;
    lab = labs[experiment.value][lookup ? metric.value : 'default'];
    slider.max = lab.samples.length - 1;
    slider.value = lab.default;
    select('note').textContent = lab.note;
    select('chart-title').textContent = lab.title;
    draw();
}
experiment.addEventListener('change', change);
metric.addEventListener('change', change);
slider.addEventListener('input', draw);
select('chart').addEventListener('click', event => {
    const {left, width} = select('chart').getBoundingClientRect();
    const x = 720 * (event.clientX - left) / width;
    slider.value = Math.round((x - 66) / 634 * (lab.samples.length - 1));
    draw();
});
change();
new ResizeObserver(() => {
    if (window.frameElement) {
        const height = Math.ceil(document.querySelector('main').getBoundingClientRect().height) + 2;
        window.frameElement.style.height = height + 'px';
    }
}).observe(document.querySelector('main'));
</script>
</html>
'''


def main():
    experiments = load_experiments()
    html = HTML.replace('__DATA__', json.dumps(experiments, ensure_ascii=False))
    html = html.replace('__COLORS__', json.dumps(COLORS))
    (HERE / 'architecture-lab.html').write_text(html, encoding='utf-8')
    (HERE.parent / 'images' / 'architecture-coverage.svg').write_text(
        coverage_svg(experiments['coverage']['default']), encoding='utf-8')
    for section in experiments.values():
        for data in section.values():
            index = data['default']
            values = ', '.join(f'{r["label"]}={r["values"][index]:.3f}' for r in data['series'])
            print(f'{data["title"]} [{data["samples"][index]}] · {values}')


if __name__ == '__main__':
    main()
