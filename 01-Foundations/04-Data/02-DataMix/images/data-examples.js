// Example schedules retain the reference's per-stage weights and sampling units.
const scheduleCases = {
  "lifecycle-weights": {
    domains: ["通用文本与指令", "代码", "数学与推理", "科学与专业", "其他语言与任务", "Agent 与交互", "偏好与对齐"],
    stages: ["Pre-training", "Mid-training", "Cold-start", "Reasoning RL", "Mixed SFT", "Agent / Mixed RL"],
    weights: [
      [50,20,10,10,10,0,0], [25,25,25,15,10,0,0],
      [0,10,55,0,0,35,0], [0,30,50,0,0,20,0],
      [20,15,30,0,0,25,10], [0,15,25,0,0,40,20],
    ],
    units: ["T token", "T token", "条示范", "个任务", "条示范", "个任务"],
    budgets: [20, .5, 50000, 100000, 1000000, 100000],
  },
};
function setupExample(id) {
  if (scheduleCases[id]) {
    const schedule = scheduleCases[id];
    control(
      "stage",
      "调整阶段",
      schedule.stages.map((name, i) => [i, name]),
      0,
    );
    control(
      "domain",
      "观察域",
      schedule.domains.map((name, i) => [i, name]),
      1,
    );
    slider("mult", "该域权重倍率", 0, 3, .1, 1);
    nums("budgetFactor", "阶段预算倍率", [.5, 1, 2], 1);
  } else if (id === "six") {
    nums("capacity", "每块容量", [3072, 4096, 6144, 8192], 4096);
    control("order", "装箱方式", [["example", "示例顺序 A B D E C F"], [
      "seq",
      "原序 A B C D E F",
    ], ["bfd", "按长度降序最佳适配"]], "example");
  } else {
    control("basis", "固定条件", [["count","相同样本数"],["tokens","各批 32,768 token"]], "count");
    nums("batch", "每批样本数", [1, 2, 4, 8, 16], 4);
    nums("short", "A 序列长度", [512, 1024, 2048, 4096], 1024);
    nums("long", "B 序列长度", [1024, 2048, 4096, 8192, 16384], 8192);
  }
}
function renderExample(id, v) {
  if (scheduleCases[id]) {
    const s = scheduleCases[id],
      stage = Number(v.stage),
      domain = Number(v.domain);
    const adjusted = s.weights.map((row, j) => {
      const weights = row.map((w, i) =>
        j === stage && i === domain ? w * v.mult : w
      );
      const total = weights.reduce((a, b) => a + b);
      return weights.map((w) => w / total);
    });
    const structure = s.stages.map((name, i) =>
      name + bars([adjusted[i].map((w, j) => [w * 100, w ? pct(w) : "", j])])
    ).join("");
    const budget = s.budgets[stage] * v.budgetFactor, unit = s.units[stage];
    const amount = budget * adjusted[stage][domain];
    return {
      title: "阶段配比与实际消费",
      structure,
      result: s.stages[stage] + " · " + s.domains[domain] + " " +
        pct(adjusted[stage][domain]) + "　预计消费 " +
        amount.toLocaleString("zh-CN", { maximumFractionDigits: unit === "T token" ? 4 : 0 }) + " " +
        unit,
      desc: s.domains.map((name, i) =>
        name + " " + pct(adjusted[stage][i])
      ).join(" / ") + "。阶段预算 " + budget.toLocaleString() + " " + unit +
        "。按改变后的权重重新归一化。",
    };
  }
  if (id === "six") {
    const lengths = [2048, 1536, 1024, 512, 2560, 512],
      capacity = Number(v.capacity);
    const order = v.order === "example"
      ? [0, 1, 3, 4, 2, 5]
      : [0, 1, 2, 3, 4, 5];
    const bins = pack(
      order.map((i) => lengths[i]),
      capacity,
      v.order === "bfd" ? "bfd" : "seq",
    );
    const segment = (i) => [
      100 * lengths[i] / capacity,
      String.fromCharCode(65 + i) + " " + lengths[i],
      i,
    ];
    const structure = "逐条 Padding" +
      bars(lengths.map((_, i) => [segment(i)])) + "装箱后" +
      bars(bins.map((bin) => bin.items.map((item) => segment(order[item.i]))));
    return {
      title: "六条样本的 Padding 与 Packing",
      structure,
      result: "有效 8,192 token　逐条分配 " + fmt(6 * capacity) +
        " 槽　装箱分配 " + fmt(bins.length * capacity) + " 槽",
      desc: "装箱后 " + bins.length + " 块，利用率 " +
        pct(8192 / (bins.length * capacity)) + "。改变容量时样本长度保持固定。",
    };
  }
  const count = Number(v.batch), short = Number(v.short), long = Number(v.long);
  const countControl = document.querySelector('select[aria-label="每批样本数"]');
  countControl.parentElement.style.display = v.basis === "tokens" ? "none" : "";
  const lengths = [short, long];
  const counts = lengths.map(n => v.basis === "tokens" ? 32768 / n : count);
  const totals = lengths.map((n,i) => n*counts[i]);
  const pairs = lengths.map((n,i) => totals[i]*(n+1)/2);
  const rows = lengths.map((n,i) => "Batch "+["A","B"][i]+" · "+fmt(totals[i])+" token"+
    bars([[[100*totals[i]/Math.max(...totals), counts[i]+" × "+n, i]]]));
  return {
    title: v.basis === "tokens" ? "等 token 的两批序列" : "等样本数的两批序列",
    structure: rows.join(""),
    result: "B/A 处理量 "+(totals[1]/totals[0]).toFixed(2)+" 倍　因果位置对 "+
      (pairs[1]/pairs[0]).toFixed(2)+" 倍",
    desc: "独立完整因果注意力，A 访问 "+fmt(pairs[0])+" 对，B 访问 "+fmt(pairs[1])+
      " 对。固定 token 时按长度直接推算条数。",
  };
}
