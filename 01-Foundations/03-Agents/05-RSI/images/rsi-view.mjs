import {budget, decodeTraffic, defaults, objective, search, selection, workflow} from "./rsi-lab.mjs";

const colors = ["#1c6684", "#9d551d", "#6f4197", "#397159"];
const count = new Intl.NumberFormat("zh-CN", {maximumFractionDigits: 2});
const number = (x, digits = 2) => x.toFixed(digits);

function chart(series, xName, yName, yMax) {
    const points = series.flatMap(item => item.points);
    const xMin = Math.min(...points.map(p => p[0]));
    const xMax = Math.max(...points.map(p => p[0]));
    const x = value => 65 + 591 * (value - xMin) / Math.max(xMax - xMin, 1);
    const y = value => 197 - 153 * value / yMax;
    const ticks = Array.from({length: 5}, (_, i) => {
        const v = i * yMax / 4;
        const t = xMin + (xMax - xMin) * i / 4;
        return '<path d="M65 ' + y(v) + 'H656" stroke="#d7e2eb"/>'
            + '<text x="57" y="' + (y(v) + 4) + '" text-anchor="end">' + count.format(v) + '</text>'
            + '<text x="' + x(t) + '" y="215" text-anchor="middle">' + count.format(t) + '</text>';
    }).join("");
    const legend = series.map(({name}, i) => '<text x="' + (65 + i * 150) + '" y="256" fill="'
        + colors[i] + '">' + name + '</text>').join("");
    const lines = series.map(({points}, i) => '<polyline fill="none" stroke="' + colors[i]
        + '" stroke-width="2.6" points="' + points.map(([a, b]) => x(a) + ',' + y(b)).join(' ') + '"/>').join("");
    return '<svg role="img" aria-label="' + xName + '与' + yName
        + '" viewBox="0 0 680 275" font-size="13" fill="#22344a">'
        + '<text x="14" y="22">' + yName + '</text>' + ticks + lines
        + '<text x="656" y="233" text-anchor="end">' + xName + '</text>' + legend + '</svg>';
}
const line = (name, length, f) => ({name, points: Array.from({length}, (_, i) => f(i))});

const selectedPanel = new URLSearchParams(window.location.search).get("panel");
const availablePanels = new Set(["search", "graph", "noise", "cost"]);

function mount(id, fields, draw) {
    const section = document.getElementById(id);
    if (availablePanels.has(selectedPanel) && selectedPanel !== id) {
        section.hidden = true;
        return;
    }
    const plot = document.createElement("div");
    const read = new Map();
    for (const [key, title, min, max] of fields) {
        const label = document.createElement("label");
        label.textContent = title;
        const input = document.createElement("input");
        Object.assign(input, {type: "number", min, max, value: defaults[key]});
        label.append(input);
        section.append(label);
        read.set(key, input);
        input.addEventListener("input", update);
    }
    section.append(plot);
    function update() {
        if ([...read.values()].some(input => !input.checkValidity() || input.value === "")) return;
        const settings = Object.fromEntries([...read].map(([key, input]) => [key, input.valueAsNumber]));
        plot.innerHTML = draw(settings);
    }
    update();
}

mount("search", [
    ["start", "起点", 0, 100], ["bins", "Archive 分桶", 1, 30], ["step", "变异幅度", 1, 100],
    ["budget", "每种评价次数", 1, 500], ["seed", "种子", 0, 10000000], ["repeats", "重复次数", 1, 60]
], settings => {
    const result = search(settings);
    const readout = result.map(({name, points, hits}) =>
        name + " " + number(points.at(-1)[1], 4) + "（达到 0.99：" + hits + "/" + settings.repeats + "）").join("　");
    return "<output>终点均值与命中次数　" + readout + "</output>"
        + chart([line("双峰目标函数", 101, i => [i, objective(i)])], "整数位置", "目标值", 1.01)
        + chart(result, "评价次数", "平均历史最优目标值", 1.01);
});
function structure(fanout, output, slow) {
    const branches = Array.from({length: fanout}, (_, i) => "Generate " + (i + 1)).join(" · ");
    return '<figure class="structure"><figcaption>当前拓扑与节点间数据</figcaption>'
        + '<div><strong>条件修订</strong>　Generate → Review → Revise（' + slow + '% 任务）</div>'
        + '<div><strong>并行聚合</strong>　' + branches + ' → Aggregate</div>'
        + '<div>每条分支边 ' + output + ' Token，聚合输入因分支额外增加 ' + fanout * output
        + ' Token</div></figure>';
}

function timeline(fanout, slots, finish) {
    const concurrent = Math.min(fanout, slots);
    const x = seconds => 80 + seconds * 575 / finish;
    const rows = Array.from({length: concurrent}, (_, i) =>
        '<text x="14" y="' + (58 + i * 26) + '">槽位 ' + (i + 1) + '</text>').join("");
    function task(name, start, end, lane, color) {
        const y = 42 + lane * 26;
        return '<rect x="' + x(start) + '" y="' + y + '" width="' + (x(end) - x(start) - 2)
            + '" height="22" rx="3" fill="' + color + '"/>'
            + '<text x="' + ((x(start) + x(end)) / 2) + '" y="' + (y + 15)
            + '" fill="white" text-anchor="middle">' + name + '</text>';
    }
    const bars = Array.from({length: fanout}, (_, i) => {
        const start = 2 * Math.floor(i / slots);
        return task("G" + (i + 1), start, start + 2, i % slots, colors[0]);
    }).join("") + task("聚合", finish - 1, finish, 0, colors[2]);
    const height = 72 + concurrent * 26;
    return '<svg viewBox="0 0 680 ' + height + '" role="img" aria-label="并行生成与聚合执行时序"'
        + ' font-size="13" fill="#22344a"><text x="14" y="22">并行结构的执行时序</text>'
        + rows + bars + '<text x="80" y="' + (height - 8) + '">0 s</text>'
        + '<text x="655" y="' + (height - 8) + '" text-anchor="end">' + finish + ' s</text></svg>';
}

mount("graph", [
    ["fanout", "生成分支", 1, 12], ["slots", "槽位", 1, 12], ["input", "基础输入 Token", 1, 8000],
    ["output", "每节点输出 Token", 1, 2000], ["slow", "触发审查比例 %", 0, 100]
], ({fanout, slots, input, output, slow}) => {
    const get = p => workflow(fanout, p, input, output, slow / 100);
    const readout = Object.entries(get(slots)).map(([name, o]) =>
        name + " " + number(o.seconds) + " s / " + count.format(o.calls)
        + " 次调用 / " + count.format(o.tokens) + " Token"
        + (o.p95 === undefined ? "" : " / p95 " + o.p95 + " s")).join("<br>");
    const keys = {direct: "直接生成", serial: "串行修订", parallel: "并行聚合", conditional: "条件修订均值"};
    return "<output>" + readout + "</output>" + chart(
        Object.entries(keys).map(([key, name]) => line(name, 12, i => [i + 1, get(i + 1)[key].seconds])),
        "执行槽位", "完成时间 (s)", Math.max(5, get(1).parallel.seconds)
    ) + structure(fanout, output, slow) + timeline(fanout, slots, get(slots).parallel.seconds);
});
mount("noise", [
    ["samples", "每候选样本", 5, 300], ["candidates", "候选数", 1, 300], ["rate", "真实成功率 %", 1, 99]
], ({samples, candidates, rate}) => {
    const p = rate / 100;
    const apparent = 100 * selection(samples, candidates, p);
    const sizes = [...new Set([samples, 2 * samples, 4 * samples])];
    return "<output>选择集期望 " + number(apparent) + "% · 独立集期望 " + rate + "% · 偏差 +"
        + number(apparent - rate) + " 个百分点</output>"
        + chart([...sizes.map(n => line("n = " + n, 26, i => {
            const m = 1 + Math.round(i * 299 / 25);
            return [m, 100 * selection(n, m, p)];
        })), {name: "独立集期望", points: [[1, rate], [300, rate]]}], "候选数", "准确率 (%)", 100);
});
function decodeView(traffic) {
    const bars = [
        ["Dense 权重读取", traffic.denseMs],
        ["MoE 权重读取", traffic.moeMs],
        ["MoE 派发", traffic.dispatchMs],
        ["MoE 合并", traffic.dispatchMs]
    ];
    const max = Math.max(...bars.map(([, ms]) => ms));
    const activated = Math.round(traffic.expectedExperts);
    const experts = Array.from({length: 256}, (_, i) =>
        '<span class="' + (i < activated ? "active" : "") + '"></span>').join("");
    const row = ([label, ms]) => '<div class="traffic-row"><span>' + label
        + '</span><meter min="0" max="' + max + '" value="' + ms + '" aria-label="' + label
        + '"></meter><span>' + number(ms, 3) + ' ms</span></div>';
    return '<figure class="structure"><figcaption>Decode 单步的数据路径与传输时间下界</figcaption>'
        + '<div class="data-path"><b>Dense</b><span>HBM</span> → <span>Dense FFN</span> → <span>输出</span></div>'
        + '<div class="data-path"><b>MoE</b><span>Router</span> → <span>Dispatch</span> → <span>Experts</span>'
        + ' → <span>Combine</span> → <span>输出</span></div>'
        + '<p>每层期望触达 ' + number(traffic.expectedExperts, 1) + ' / 256 个路由专家（色块表示期望规模）</p>'
        + '<div class="expert-grid" aria-hidden="true">' + experts + '</div>'
        + '<p>权重流量：Dense ' + number(traffic.denseBytes / 1e9) + ' GB，MoE '
        + number(traffic.moeBytes / 1e9) + ' GB。派发和合并各 '
        + number(traffic.dispatchBytes / 1e6) + ' MB。</p>'
        + bars.map(row).join("") + '</figure>';
}

mount("cost", [
    ["rounds", "轮次", 1, 100], ["proposals", "每轮候选", 1, 64], ["tasks", "任务/候选", 1, 500],
    ["tokens", "Token/任务", 1, 65536], ["rollouts", "重复执行", 1, 8], ["proposal", "提案 Token", 0, 32768],
    ["batch", "Decode 批大小", 1, 128], ["hbm", "聚合 HBM GB/s", 100, 100000],
    ["fabric", "跨卡链路 GB/s", 1, 2000], ["remote", "跨卡路由 %", 0, 100]
], ({rounds, proposals, tasks, tokens, rollouts, proposal, batch, hbm, fabric, remote}) => {
    const get = candidates => budget(rounds, candidates, tasks, tokens, rollouts, proposal);
    const current = get(proposals);
    return "<output>" + count.format(current.runs) + " 次任务执行 · 评价 "
        + count.format(current.evaluated) + " Token · 含提案 " + count.format(current.total)
        + " Token<br>Dense " + number(current.dense / 1e18, 4) + " EFLOP · MoE "
        + number(current.moe / 1e18, 4) + " EFLOP</output>"
        + chart(["dense", "moe"].map(key => line(key, 64, i => [i + 1, get(i + 1)[key] / 1e18])),
            "每轮候选", "前向计算代理 (EFLOP)", get(64).dense / 1e18)
        + decodeView(decodeTraffic(batch, hbm, fabric, remote));
});
