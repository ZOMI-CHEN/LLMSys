"use strict";
const ink = "#1a2a3b";
const muted = "#516277";
const grid = "#dce4ec";
const blue = "#225db8";
const teal = "#007b71";
const red = "#a63545";
const amber = "#9b530b";
const KiB = 1024;
const GiB = 1024 ** 3;
const fmt = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format;
const byId = id => document.getElementById(id);

function svgEl(type, attrs, label = "") {
  const el = document.createElementNS("http://www.w3.org/2000/svg", type);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  if (label) el.textContent = label;
  return el;
}

function chart(svg, series, {xDomain, yDomain, xTicks, yTicks, xTitle, yTitle, xFormat = fmt, yFormat = fmt, cursor, marker, width = 520}) {
  width = Math.min(width, Math.max(285, svg.parentElement.clientWidth - 18));
  const height = 240;
  const left = 53, right = width - 17, top = 21, bottom = height - 47;
  const map = ([x, y]) => [
    left + (right - left) * (x - xDomain[0]) / (xDomain[1] - xDomain[0]),
    bottom - (bottom - top) * (y - yDomain[0]) / (yDomain[1] - yDomain[0]),
  ];
  svg.setAttribute("viewBox", [0, 0, width, height].join(" "));
  svg.replaceChildren();
  const line = (x1, y1, x2, y2, stroke, dash) =>
    svg.append(svgEl("line", {x1, y1, x2, y2, stroke, "stroke-dasharray": dash || ""}));
  const label = (x, y, content, anchor = "middle") =>
    svg.append(svgEl("text", {x, y, fill: muted, "font-size": 13, "text-anchor": anchor}, content));
  for (const value of yTicks) {
    const [, y] = map([0, value]);
    line(left, y, right, y, grid);
    label(left - 7, y + 4, yFormat(value), "end");
  }
  for (const value of xTicks) {
    const [x] = map([value, 0]);
    line(x, top, x, bottom, grid);
    label(x, bottom + 18, xFormat(value));
  }
  line(left, bottom, right, bottom, muted);
  label(left, 13, yTitle, "start");
  label((left + right) / 2, height - 7, xTitle);
  for (const {points, color, dash} of series) {
    if (!points.length) continue;
    svg.append(svgEl("polyline", {
      points: points.map(point => map(point).map(v => v.toFixed(2)).join(",")).join(" "),
      fill: "none", stroke: color, "stroke-width": 2.4, "stroke-dasharray": dash || "",
      "stroke-linejoin": "round", "stroke-linecap": "round", "vector-effect": "non-scaling-stroke",
    }));
  }
  if (marker) {
    const [x] = map([marker.x, 0]);
    line(x, top, x, bottom, amber, "3 3");
    label(x + 5, top + 15, marker.label, "start");
  }
  if (cursor) {
    const [x] = map([cursor.x, 0]);
    line(x, top, x, bottom, muted, "4 4");
    for (const {y, color} of cursor.values || []) {
      const [, center] = map([0, y]);
      svg.append(svgEl("circle", {cx: x, cy: center, r: 4, fill: color, stroke: "white"}));
    }
  }
}

function watchChartWidth(render) {
  const main = document.querySelector("main");
  let width = main.clientWidth;
  new ResizeObserver(() => {
    if (main.clientWidth !== width) {
      width = main.clientWidth;
      render();
    }
  }).observe(main);
}

function readouts(target, values) {
  target.replaceChildren(...values.map(([name, value]) => {
    const wrap = document.createElement("div");
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = name;
    dd.textContent = value;
    wrap.append(dt, dd);
    return wrap;
  }));
}

function bars(target, rows, max, suffix) {
  target.replaceChildren(...rows.map(({name, segments}) => {
    const row = document.createElement("div");
    const label = document.createElement("div"), track = document.createElement("div");
    row.className = "bar-row";
    label.className = "bar-label";
    track.className = "track";
    const title = document.createElement("span"), value = document.createElement("strong");
    title.textContent = name;
    value.textContent = fmt(segments.reduce((sum, s) => sum + s.value, 0)) + " " + suffix;
    label.append(title, value);
    for (const {value, color} of segments) {
      const part = document.createElement("span");
      part.style.width = (max > 0 ? value / max * 100 : 0) + "%";
      part.style.background = color;
      track.append(part);
    }
    row.append(label, track);
    return row;
  }));
}

const models = {
  dense: {name: "50B Dense", vocab: 248320, limit: 262144, base: 1e7, variable: 65536,
    fixed: 48 * (64 * 128 * 128 * 4 + 12288 * 4 * 2), attentionLayers: 16, indexLayers: 0},
  moe: {name: "500B-A40B", vocab: 131072, limit: 1048576, base: 8e6, variable: 57 * KiB,
    fixed: 0, attentionLayers: 48, indexLayers: 12},
};

function load(model, tokens, batch, vocab, allLogits, bytesPerElement) {
  const visible = model.indexLayers ? Math.min(tokens, 2048) : tokens;
  const pairs = visible * (visible + 1) / 2 + (tokens - visible) * visible;
  return {
    visible, pairs, index: model.indexLayers * tokens * (tokens + 1) / 2,
    kv: tokens * model.variable * batch / GiB,
    fixed: model.fixed * batch / GiB,
    vocabGiB: vocab * 6144 * 4 / GiB,
    logits: 2 * vocab * 6144 * (allLogits ? tokens : 1) * batch,
    ngramMiB: tokens * batch * 2048 * bytesPerElement / KiB ** 2,
    ngramProjection: tokens * batch * 2 * 2048 * 6144,
  };
}

function frequencies(base, k, scale, originalLength) {
  const omega = base ** (-k / 32);
  const turns = originalLength * omega / (2 * Math.PI);
  const ramp = Math.max(0, Math.min(1, (turns - 1) / 31));
  return [omega, omega / scale, omega * ((1 - ramp) / scale + ramp)];
}
