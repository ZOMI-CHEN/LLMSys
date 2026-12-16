const modelPaths = {
  dense: 'LLMSys-50B Dense ｜ 64 层，GDN → GDN → GDN → Gated GQA（×16 组），每层 SwiGLU 中间宽度 30,720',
  moe: 'LLMSys-500B-A40 MoE ｜ 48 层 DSA，每四层共享一次索引。每层路由从 256 个专家选 16 个，另有 1 个共享专家，专家中间宽度 2,176',
};

// Four possible next tokens. Update only the logits for this prefix.
const prefixes = {
  split: {context: '24 = 20 +', labels: ['4', '3', '2', '5'], teacher: [.65,.23,.08,.04]},
  repair: {context: '24 = 20 + 3。', labels: ['等等', '核对', '所以', '于是'], teacher: [.46,.44,.06,.04]},
};
function fitPrefix(teacher, hard) {
  const target = hard ? [1,0,0,0] : teacher;
  const z = [.38,.34,.18,.10].map(Math.log);
  return Array.from({length: 41}, () => {
    const w = z.map(Math.exp);
    const sum = w.reduce((a,b) => a+b);
    const p = w.map(v => v/sum);
    const kl = teacher.reduce((s,q,i) => s+q*Math.log(q/p[i]), 0);
    p.forEach((q,i) => { z[i] += .5*(target[i]-q); });
    return {p,kl};
  });
}

function probabilities(p, candidates, shared) {
  const attempts = Math.ceil(candidates / shared);
  const hit = 1 - (1 - p) ** attempts;
  return {attempts, hit, mixed: Math.max(0, hit - p ** attempts)};
}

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
  // From images/: node post-training-lab.mjs
  const {hit, mixed} = probabilities(0.1, 16, 1);
  const pipe = schedule([16, 32, 8], 0);
  const near = (a, b) => Math.abs(a - b) < 1e-10;
  const soft = fitPrefix(prefixes.split.teacher, false);
  const hard = fitPrefix(prefixes.split.teacher, true);
  const checks = [
    soft[40].kl < soft[0].kl && hard[40].kl > soft[40].kl,
    soft.every(({p}) => near(p.reduce((a,b) => a+b),1)),
    near(probabilities(.1, 8, 1).mixed * 256, 145.80039168),

    near(hit, 0.8146979811148158), near(mixed, hit),
    near(probabilities(.1, 16, 4).hit, .3439),
    probabilities(0, 8, 1).mixed === 0,
    probabilities(1, 8, 1).mixed === 0,
    probabilities(.5, 4, 4).mixed === 0,
    pipe.growth === 8, pipe.pipeline.at(-1).end === 15,
    pipe.synchronous.at(-1).end === 21,
    schedule([16, 32, 8], 3).growth === 0,
  ];
  if (!checks.every(Boolean)) throw new Error('算例校验失败');
  console.log({soft40:soft[40],hard40:hard[40],hit, expectedGroups: 128 * mixed, tokens: 128 * 16 * 1024, queuedAt10s: 10 * pipe.growth});
}

const candidates = [4, 8, 16, 32, 64, 128];
const sharedValues = [1, 2, 4, 8];
const levels = [512, 1024, 4096, 16384];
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
  const mode = ['rollout', 'signal', 'pipeline', 'distill'].includes(location.hash.slice(1)) ? location.hash.slice(1) : 'rollout';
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

  if (mode === 'distill') {
    heading.textContent = '同一前缀下的硬目标与软目标';
    add('prefix','学生前缀','split',Object.entries(prefixes).map(([id,row]) => [id,row.context]));
    add('step','更新步数',10,null,0,40);
    note.textContent = '四个候选均为教学设定。只更新当前前缀的四个 logit，步长 0.5。两条曲线都用教师到学生的 KL 评估，单位为 nat。';
  } else if (mode === 'pipeline') {
    heading.textContent = '在线闭环的时间线与背压';
    add('task', '反馈路径', 'rules', [['rules', '规则验证'], ['tools', '规则验证 + 工具等待']]);
    add('g', '生成速率（条/秒）', 16, null, 4, 48);
    add('r', '基础验证速率（条/秒）', 32, null, 4, 48);
    add('u', '更新速率（条/秒）', 8, null, 4, 48);
    add('wait', '工具额外等待（秒/批）', 3, null, 0, 8);
    add('time', '累积时长（秒）', 10, null, 0, 60);
    note.textContent = '每批 32 条。时间线允许各阶段各占一条资源通道，且暂不限制缓冲。积压以稳定供给开始后计时，不含前两段的启动延迟。所有速率是教学设定。';
  } else {
    heading.textContent = mode === 'rollout' ? 'Rollout 预算与发现概率' : '不同难度下的组内奖励信号';
    add('p', '单次正确率（%）', 10, null, 0, 100);
    slider('k', '每题 Rollout 数', candidates, 16);
    slider('shared', '同成败分支宽度', sharedValues, 1);
    if (mode === 'rollout') {
      slider('questions', '题数', [32, 64, 128, 256, 512], 128);
      slider('tokens', '平均生成长度（Token）', levels, 1024);
      add('model', '参考模型', 'dense', [['dense', 'LLMSys-50B Dense'], ['moe', 'LLMSys-500B-A40 MoE']]);
      note.textContent = '分支宽度为 1 时独立采样。横轴按离散档位等距排列。点标当前工作点，曲线对照独立采样和所选分支结构。';
    } else {
      slider('budget', '总候选预算（条）', [256, 512, 1024, 2048, 4096], 2048);
      note.textContent = '固定题目成功率。完全共享组内的轨迹成败相同，各组相互独立。混合组读数是期望值。';
    }
  }

  function update() {
    if (mode === 'distill') {
      const {context,labels,teacher} = prefixes[value('prefix')];
      const step = number('step');
      const runs = [true,false].map(hard => fitPrefix(teacher, hard));
      const curves = runs.map((run,i) => ({name:i?'软目标':'硬目标',values:run.map(row=>row.kl)}));
      showPath('学生写到「' + context + '」', ['读取教师分布','更新四个 logit','比较学生分布']);
      const rows = [teacher,...runs.map(run=>run[step].p)];
      const table = '<table><thead><tr><th>分布</th>'+labels.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+
        rows.map((row,i)=>'<tr><th>'+['教师','硬目标','软目标'][i]+'</th>'+row.map(q=>'<td>'+pct(q)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
      drawing.innerHTML = table + chart('更新步数','相对教师的 KL（nat）',runs[0].map((_,i)=>i),curves,step,
        Math.ceil(10*Math.max(...curves.flatMap(c=>c.values)))/10,v=>v.toFixed(2),5);
      result.textContent = curves.map(c=> c.name+' KL '+c.values[step].toFixed(4)).join(' ｜ ');
      return;
    }
    if (mode === 'pipeline') {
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
      return;
    }
    const p = number('p') / 100;
    const k = number('k');
    const shared = number('shared');
    const chosen = probabilities(p, k, shared);
    const outcomes = candidates.map(count => probabilities(p, count, shared));
    if (mode === 'rollout') {
      const questions = number('questions');
      const length = number('tokens');
      const model = value('model');
      showPath(modelPaths[model] + ' ｜ ' + chosen.attempts + ' 个独立尝试分支',
        model === 'moe'
          ? ['DSA', 'Top-16 路由 + 共享专家', '专家输出合并', '后续层与 LM Head']
          : ['GDN 或 Gated GQA', '每个 Token 经过同一 SwiGLU', '后续层与 LM Head']);
      const block = model === 'moe' ? 48 : 64;
      const visits = model === 'moe' ? 17 : 1;
      const tokenCount = questions * k * length;
      const info = '按每个生成位置一次解码估算，' + block + ' 层共 ' + format.format(tokenCount * block * visits) +
        (visits === 1 ? ' 次 Dense FFN 调用' : ' 次专家调用（含共享专家）') + '，每次调用计一个位置，不代表等量运算。';
      drawing.innerHTML = chart('每题 Rollout 数（档位）', '至少一次正确（%）', candidates, [
        {name: '独立采样', values: candidates.map(count => 100 * probabilities(p, count, 1).hit)},
        {name: '当前分支结构', values: outcomes.map(outcome => 100 * outcome.hit)},
      ], candidates.indexOf(k), 100, Math.round);
      result.textContent = '发现概率 ' + pct(chosen.hit) + '｜' + format.format(questions * k) + ' 条轨迹｜' +
        format.format(questions * k * length) + ' 生成 Token｜每题 ' + format.format(k * length) +
        ' Token｜每题相对单条 512 Token 基线 ' + (k*length/512) + '×｜期望混合组 ' + (questions * chosen.mixed).toFixed(2) + '。' + info;
    } else {
      const budget = number('budget');
      const groups = candidates.map((count, i) => Math.floor(budget / count) * outcomes[i].mixed);
      structure.textContent = '每题 ' + k + ' 条候选 → ' + chosen.attempts + ' 次独立尝试 → 检查组内是否同时出现 0 和 1';
      drawing.innerHTML = chart('每题 Rollout 数（档位）', '概率（%）', candidates, [
        {name: '至少一次正确', values: outcomes.map(outcome => 100 * outcome.hit)},
        {name: '组内有差异', values: outcomes.map(outcome => 100 * outcome.mixed)},
      ], candidates.indexOf(k), 100, Math.round)
      + chart('每题 Rollout 数（档位）', '混合组（组）', candidates, [
        {name: '固定总预算的期望', values: groups},
      ], candidates.indexOf(k), Math.max(4, Math.ceil(Math.max(...groups) / 4) * 4), Math.round);
      result.textContent = '题组数 ' + Math.floor(budget / k) + '｜发现概率 ' + pct(chosen.hit) +
        '｜混合组概率 ' + pct(chosen.mixed) + '｜期望混合组 ' + groups[candidates.indexOf(k)].toFixed(2);
    }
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
