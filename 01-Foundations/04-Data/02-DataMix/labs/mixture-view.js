// Curves and held-out points come from the same seeded runs as the summary table.
function scatter(trials) {
  const canvas = document.querySelector("canvas"), ctx = canvas.getContext("2d");
  canvas.style.display = "block";
  ctx.clearRect(0, 0, 820, 240);
  const scores = trials.flatMap(t => [t.predicted, t.measured]);
  const lo = Math.floor(Math.min(...scores)*100)/100;
  const hi = Math.ceil(Math.max(...scores)*100)/100;
  const x = value => 85 + 675*(value-lo)/(hi-lo);
  const y = value => 188 - 147*(value-lo)/(hi-lo);
  ctx.font = "15px system-ui";
  for (let i=0; i<=4; i++) {
    const value = lo + (hi-lo)*i/4;
    ctx.fillStyle = "#425666";
    ctx.fillText(value.toFixed(3), 20, y(value)+4);
    ctx.fillText(value.toFixed(3), x(value)-18, 210);
    ctx.strokeStyle = "#e1e7eb";
    ctx.beginPath(); ctx.moveTo(x(lo), y(value)); ctx.lineTo(x(hi), y(value)); ctx.stroke();
  }
  ctx.strokeStyle = "#838f9b";
  ctx.beginPath(); ctx.moveTo(x(lo), y(lo)); ctx.lineTo(x(hi), y(hi)); ctx.stroke();
  ctx.fillStyle = "#148477";
  for (const t of trials) {
    ctx.beginPath(); ctx.arc(x(t.predicted), y(t.measured), 5, 0, 2*Math.PI); ctx.fill();
  }
  ctx.fillStyle = "#354d56";
  ctx.fillText("实测验证损失（nats）", 12, 23);
  ctx.fillText("回归预测损失（nats）", 345, 235);
}
function renderStudy(data, v) {
  const names = ["通用文本", "代码", "数学"];
  if (v.chart === "scatter") scatter(data.heldout);
  else {
    const steps = data.history.map((_, i) => i+1);
    plot(steps, names.map((name, i) => [name, s => 100*data.history[s-1][i]]),
      "代理更新步数", "超额损失策略 · 域权重（%）", 100);
  }
  const row = data.rows.find(r => r.mode === v.mode && r.method === v.method);
  return {
    title: "同一代理模型下的配比选择",
    structure: names.map((n,i)=>n+" "+pct(row.weights[i])).join("　"),
    result: "验证损失 "+row.losses.map(n=>n.toFixed(3)).join(" / ")+
      "　加权 "+row.score.toFixed(3)+" nats　平均曝光 "+row.epochs.map(n=>n.toFixed(1)).join(" / ")+" 次",
    desc: "分域读取 "+row.counts.map(fmt).join(" / ")+" 条。搜索 "+row.search+"，最终训练 "+
      row.steps+"，最终验证 1，合计 "+row.total+" 等价步。留出配方预测 RMSE "+data.rmse.toFixed(4)+" nats。",
  };
}
