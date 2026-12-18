function probabilities(p, candidates, shared) {
  const attempts = Math.ceil(candidates / shared);
  const hit = 1 - (1 - p) ** attempts;
  return {attempts, hit, mixed: Math.max(0, hit - p ** attempts)};
}

const candidates = [4, 8, 16, 32, 64, 128];
const sharedValues = [1, 2, 4, 8];
const levels = [512, 1024, 4096, 16384];

function allocation(p, count, shared, budget, length) {
  const outcome = probabilities(p, count, shared);
  const prompts = Math.floor(budget/count);
  return {...outcome, prompts, groups: prompts*outcome.mixed, tokens: prompts*count*length};
}
if (typeof document === 'undefined') {
  for(const [g,expected] of [[8,145.80039168],[16,104.28134158269641]]) {
    const row=allocation(.1,g,1,2048,1024);
    if(Math.abs(row.groups-expected)>1e-8 || row.tokens!==2097152) throw Error('budget');
    console.log(row);
  }
  if(probabilities(1,8,1).mixed || probabilities(0,8,1).mixed ||
    Math.abs(probabilities(.1,16,4).hit-.3439)>1e-9) throw Error('edge');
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


  heading.textContent = '固定生成预算下的采样与覆盖';
  add('basis','固定的预算','count',[['count','候选总数'],['tokens','生成 Token 总数']]);
  slider('budget','候选预算（条）',[512,1024,2048,4096,8192],2048);
  slider('limit','生成预算（Token）',[2097152,4194304,8388608,16777216],2097152);
  slider('tokens','平均生成长度（Token）',levels,1024);
    add('p', '单次正确率（%）', 10, null, 0, 100);
    slider('k', '每题 Rollout 数', candidates, 16);
    slider('shared', '同成败分支宽度', sharedValues, 1);

  for(const v of [10,50,90]){
    const b=document.createElement('button');
    b.type='button';b.textContent='成功率 '+v+'%';b.style.margin='0 5px 5px 0';
    b.onclick=()=>{params.p.input.value=v;params.p.input.dispatchEvent(new Event('input',{bubbles:true}));};
    form.append(b);
  }
  note.textContent = '横轴为等距候选档位。宽度为 1 时独立采样，宽度增大时同一分支内的候选一起成功或失败。长度只影响预算，假定单次正确率不变。';
  function update() {
    const fixed = value('basis')==='tokens';
    params.budget.input.parentElement.style.display=fixed?'none':'';
    params.limit.input.parentElement.style.display=fixed?'':'none';
    const length=number('tokens');
    const budget=fixed?number('limit')/length:number('budget');
    const p = number('p') / 100;
    const k = number('k');
    const shared = number('shared');

    const outcomes=candidates.map(g=>allocation(p,g,shared,budget,length));
    const chosen=outcomes[candidates.indexOf(k)];
    const groups=outcomes.map(row=>row.groups);
    showPath(format.format(budget)+' 条候选 × '+format.format(length)+' Token = '+format.format(chosen.tokens)+' 个生成 Token',
      [chosen.prompts+' 道题','每题 '+k+' 条','每题 '+chosen.attempts+' 次独立尝试']);
      drawing.innerHTML = chart('每题 Rollout 数（档位）', '概率（%）', candidates, [
        {name: '至少一次正确', values: outcomes.map(outcome => 100 * outcome.hit)},
        {name: '组内有差异', values: outcomes.map(outcome => 100 * outcome.mixed)},
      ], candidates.indexOf(k), 100, Math.round)
      + chart('每题 Rollout 数（档位）', '混合组（组）', candidates, [
        {name: '预期混合组数', values: groups},
      ], candidates.indexOf(k), Math.max(4, Math.ceil(Math.max(...groups) / 4) * 4), Math.round);
      const parts=[p**chosen.attempts,chosen.mixed,(1-p)**chosen.attempts];
      const segment=['全对','混合','全错'];
      drawing.insertAdjacentHTML('afterbegin','<p>'+parts.map((v,i)=>'<b style="color:'+colors[i]+'">'+segment[i]+' '+pct(v)+'</b>').join('　')+
        '</p><div style="display:flex;height:24px;border-radius:5px;overflow:hidden">'+parts.map((v,i)=>'<span style="background:'+colors[i]+';width:'+100*v+'%"></span>').join('')+'</div>');
      result.textContent = '相对每题 4 条的覆盖率 '+pct(4/k)+'｜题组数 ' + Math.floor(budget / k) + '｜发现概率 ' + pct(chosen.hit) +
        '｜混合组概率 ' + pct(chosen.mixed) + '｜期望混合组 ' + groups[candidates.indexOf(k)].toFixed(2);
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
