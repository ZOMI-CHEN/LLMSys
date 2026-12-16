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


if (typeof document === 'undefined') {
  for (const {teacher} of Object.values(prefixes)) {
    const soft = fitPrefix(teacher,false), hard = fitPrefix(teacher,true);
    if (soft[40].kl >= hard[40].kl || soft.some(x=>Math.abs(x.p.reduce((a,b)=>a+b)-1)>1e-10)) throw Error('KL');
    console.log(soft[40],hard[40]);
  }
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

    heading.textContent = '同一前缀下的硬目标与软目标';
    add('prefix','学生前缀','split',Object.entries(prefixes).map(([id,row]) => [id,row.context]));
    add('step','更新步数',10,null,0,40);
    note.textContent = '四个候选均为教学设定。只更新当前前缀的四个 logit，步长 0.5。两条曲线都用教师到学生的 KL 评估，单位为 nat。';
  function update() {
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
