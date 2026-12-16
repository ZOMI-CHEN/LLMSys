function schedule(rates, wait, batch = 32, batches = 3) {
  const durations = rates.map(rate => batch / rate);
  durations[1] += wait;
  const effective = durations.map(duration => batch / duration);
  const synchronous = [];
  const pipeline = [];
  let serialEnd = 0;
  for (let i = 0; i < batches; i++) {
    for (const [stage, duration] of durations.entries()) {
      synchronous.push({i, stage, start: serialEnd, end: serialEnd + duration});
      serialEnd += duration;
      const previousStage = stage ? pipeline.at(-1).end : 0;
      const previousBatch = i ? pipeline[(i - 1) * 3 + stage].end : 0;
      const start = Math.max(previousStage, previousBatch);
      pipeline.push({i, stage, start, end: start + duration});
    }
  }
  const growth = Math.max(0, Math.min(...effective.slice(0, 2)) - effective[2]);
  return {effective, synchronous, pipeline, growth, syncRate: batch / durations.reduce((a, b) => a + b)};
}

if (typeof document === 'undefined') {
  const run = schedule([16,32,8],0);
  if(run.pipeline.at(-1).end!==15 || run.synchronous.at(-1).end!==21 ||
    run.growth!==8 || schedule([16,32,8],3).growth!==0) throw Error('schedule');
  console.log('同步 21 秒，流水 15 秒，10 秒积压 80 条');
}
const colors = ['#215ab2', '#168275', '#a5611b'];
const format = new Intl.NumberFormat('zh-CN');
const pct = value => (100 * value).toFixed(1) + '%';
const text = (x, y, value, anchor = 'middle') =>
  '<text x="' + x + '" y="' + y + '" text-anchor="' + anchor + '">' + value + '</text>';

function svg(content, title, width, height) {
  return '<svg viewBox="0 0 ' + width + ' ' + height + '" role="img" aria-label="' + title +
    '" font-family="system-ui,sans-serif" font-size="13" fill="#263e47">' + content + '</svg>';
}

function chart(title, axis, xs, series, selected, top, labelY, tickEvery = 1) {
  const width = 510;
  const left = 49;
  const right = 486;
  const base = 153;
  const x = index => left + index * (right - left) / (xs.length - 1);
  const y = value => base - 114 * value / top;
  let body = text(left, 19, axis, 'start');
  for (let i = 0; i <= 4; i++) {
    const value = top * i / 4;
    const line = y(value);
    body += '<line x1="' + left + '" x2="' + right + '" y1="' + line + '" y2="' + line + '" stroke="#d8e3e1"/>';
    body += text(left - 7, line + 4, labelY(value), 'end');
  }
  xs.forEach((value, i) => {
    if (i % tickEvery === 0) body += text(x(i), 174, value);
  });
  body += text((left + right) / 2, 194, title);
  series.forEach(({values, name}, i) => {
    const color = colors[i];
    const points = values.map((value, index) => x(index) + ',' + y(value)).join(' ');
    body += '<polyline points="' + points + '" fill="none" stroke="' + color + '" stroke-width="2.5"/>';
    body += '<circle cx="' + x(selected) + '" cy="' + y(values[selected]) + '" r="4.5" fill="' + color + '"/>';
    body += '<line x1="' + (left + i * 151) + '" x2="' + (left + 16 + i * 151) + '" y1="215" y2="215" stroke="' + color + '" stroke-width="3"/>';
    body += text(left + 21 + i * 151, 219, name, 'start');
  });
  return svg(body, axis + '随' + title + '的变化', width, 229);
}

function timeline(run) {
  const left = 108;
  const total = run.synchronous.at(-1).end;
  const x = seconds => left + seconds * 385 / total;
  let body = text(left, 16, '横轴为教学时间（秒），方框数字是批次', 'start');
  for (const [index, [name, events]] of [
    ['同步执行', run.synchronous], ['阶段可重叠', run.pipeline],
  ].entries()) {
    const offset = 42 + index * 114;
    body += text(12, offset, name, 'start');
    ['生成', '反馈', '更新'].forEach((stage, i) => { body += text(left - 8, offset + 24 + i * 22, stage, 'end'); });
    for (const event of events) {
      const y = offset + 11 + 22 * event.stage;
      const width = x(event.end) - x(event.start);
      body += '<rect x="' + x(event.start) + '" y="' + y + '" width="' + width + '" height="17" rx="2" fill="' + colors[event.stage] + '" stroke="white"/>';
      if (width > 14) body += '<g fill="white">' + text(x(event.start) + width / 2, y + 13, event.i + 1) + '</g>';
    }
  }
  for (let i = 0; i <= 4; i++) body += text(x(total * i / 4), 259, (total * i / 4).toFixed(1));
  return svg(body, '生成、反馈、更新的三批轨迹时间线', 510, 269);
}

if (typeof document !== 'undefined') {
  const controls = document.querySelector('#controls');
  const form = document.querySelector('#lab');
  const params = {};
  const add = (id, label, initial, options, min, max, unit = '') => {
    const node = document.createElement('label');
    node.append(label);
    const input = document.createElement(options ? 'select' : 'input');
    if (options) {
      options.forEach(([value, caption]) => {
        const selected = String(value) === String(initial);
        input.add(new Option(caption, value, selected, selected));
      });
    } else {
      input.type = 'range';
      input.min = min;
      input.max = max;
      input.defaultValue = initial;
    }
    input.setAttribute('aria-label', label);
    node.append(input);
    controls.append(node);
    params[id] = {input, unit};
  };
  const slider = (id, label, choices, initial, unit = '') =>
    add(id, label, initial, choices.map(value => [value, String(value)]), 0, 0, unit);
  const number = id => Number(params[id].input.value);
  const value = id => params[id].input.value;
  const heading = document.querySelector('#heading');
  const result = document.querySelector('#results');
  const structure = document.querySelector('#structure');
  const drawing = document.querySelector('#chart');
  const note = document.querySelector('#note');

  function showPath(description, steps) {
    const path = document.createElement('span');
    path.className = 'path';
    steps.forEach((step, i) => {
      if (i) {
        const arrow = document.createElement('span');
        arrow.textContent = '→';
        path.append(arrow);
      }
      const stage = document.createElement('span');
      stage.textContent = step;
      path.append(stage);
    });
    structure.replaceChildren(description, path);
  }

    heading.textContent = '在线闭环的时间线与背压';
    add('task', '反馈路径', 'rules', [['rules', '规则验证'], ['tools', '规则验证 + 工具等待']]);
    add('g', '生成速率（条/秒）', 16, null, 4, 48);
    add('r', '基础验证速率（条/秒）', 32, null, 4, 48);
    add('u', '更新速率（条/秒）', 8, null, 4, 48);
    add('wait', '工具额外等待（秒/批）', 3, null, 0, 8);
    add('time', '累积时长（秒）', 10, null, 0, 60);
    note.textContent = '每批 32 条。时间线允许各阶段各占一条资源通道，且暂不限制缓冲。积压以稳定供给开始后计时，不含前两段的启动延迟。所有速率是教学设定。';
  function update() {
      const tool = value('task') === 'tools';
      const delay = tool ? number('wait') : 0;
      params.wait.input.disabled = !tool;
      const run = schedule(['g', 'r', 'u'].map(number), delay);
      const steady = Math.min(...run.effective);
      showPath('每批 32 条轨迹', tool
        ? ['生成', '执行工具并等待', '规则检查', '优势估计与更新']
        : ['生成', '规则检查', '优势估计与更新']);
      const time = number('time');
      const pending = Math.max(0,run.effective[0]-run.effective[1]);
      const times = Array.from({length: 61}, (_, i) => i);
      drawing.innerHTML = timeline(run) + chart('稳定供给开始后的时间（秒）', '积压（条）', times, [
        {name: '待训练', values: times.map(seconds => run.growth * seconds)},
        {name: '待验证', values: times.map(seconds => pending * seconds)},
      ], time, Math.max(4, Math.ceil(60 * Math.max(run.growth,pending) / 4) * 4), Math.round, 15);
      result.textContent = '三批同步 ' + run.synchronous.at(-1).end.toFixed(1) + ' 秒｜流水 ' + run.pipeline.at(-1).end.toFixed(1) + ' 秒｜同步 ' + run.syncRate.toFixed(2) + ' 条/秒｜流水上限 ' + steady.toFixed(2) +
        ' 条/秒｜有效反馈 ' + run.effective[1].toFixed(2) + ' 条/秒｜待训练增长 ' + run.growth.toFixed(2) +
        ' 条/秒｜' + time + ' 秒后待训练 ' + (run.growth * time).toFixed(1) + ' 条，待验证 ' + (pending*time).toFixed(1) + ' 条';
  }
  form.addEventListener('input', update);
  form.addEventListener('reset', () => requestAnimationFrame(() => {
    for (const {input} of Object.values(params)) {
      if (input.tagName !== 'SELECT' || !input.hidden) continue;
      const range = input.nextElementSibling;
      range.value = input.selectedIndex;
      range.dispatchEvent(new Event('input', {bubbles: true}));
    }
    update();
  }));
  update();

  if (parent !== window) {
    const frame = Array.from(parent.document.querySelectorAll('iframe')).find(item => item.contentWindow === window);
    if (frame) new ResizeObserver(() => { frame.style.height = document.body.offsetHeight + 2 + 'px'; })
      .observe(document.querySelector('main'));
  }
}
