/* 前端逻辑：零依赖，纯 fetch + DOM */
const $ = (id) => document.getElementById(id);
let examples = [];

const pct = (v) => (v == null ? '—' : (v * 100).toFixed(1) + '%');
const num = (v) => (v == null ? '—' : String(v));

function showQuery(q) {
  $('question').textContent = q.text;
  $('clues').innerHTML = q.clues.map((c, i) =>
    `<span class="chip"><b>${i + 1}</b> ${c}</span>`).join('');
  $('qmeta').innerHTML =
    `<span>跳数 <b>${q.hops}</b></span><span>噪声档 <b>${q.noise}</b></span>` +
    `<span>查询 ID <b>${q.qid}</b></span>`;
}

function stat(label, value, cls) {
  return `<div class="stat ${cls || ''}"><div class="stat-v">${value}</div><div class="stat-l">${label}</div></div>`;
}

function renderResult(r) {
  const card = $('answerCard');
  if (r.abstained) {
    card.className = 'answer-card blocked';
    card.innerHTML = `<div class="ans-title">已阻断作答（幻觉抑制生效）</div>
      <div class="ans-sub">${r.abstain_reason || '证据不足'}</div>`;
  } else {
    card.className = 'answer-card ok';
    card.innerHTML = `<div class="ans-title">${r.answer}</div>
      <div class="ans-sub">候选答案由混合推理路径搜索给出</div>`;
  }
  $('stats').innerHTML =
    stat('校准置信度', num(r.confidence)) +
    stat('路径打分', num(r.score)) +
    stat('搜索节点', num(r.nodes)) +
    stat('搜索器', r.searcher || '—') +
    stat('对比分', num(r.contrast)) +
    stat('证据冲突', num(r.conflicts));

  $('path').innerHTML = r.path.length
    ? `<span class="node">${r.path[0].hn}</span>` +
      r.path.map(p => `<span class="arrow">→</span><span class="rel">${p.rn}</span>` +
                      `<span class="arrow">→</span><span class="node">${p.tn}</span>`).join('')
    : '无完整路径';

  const f = r.features || {};
  $('evidence').innerHTML = `
    <div class="ev"><span>支持证据语义对齐</span><b>${num(r.positive)}</b></div>
    <div class="ev"><span>最强竞争证据</span><b>${num(r.negative)}</b></div>
    <div class="ev"><span>对比分（正例 − 反例）</span><b>${num(r.contrast)}</b></div>
    <div class="ev"><span>特征：sem / rel / pop</span><b>${num(f.sem)} / ${num(f.rel)} / ${num(f.pop)}</b></div>
    <div class="ev"><span>特征：evidence / contrast</span><b>${num(f.evidence)} / ${num(f.contrast)}</b></div>`;
  $('candidates').innerHTML = r.candidates.length
    ? r.candidates.map((c, i) => `<div class="cand"><span class="rank">#${i + 1}</span>
        <span class="cname">${c.answer}</span><b>${num(c.score)}</b></div>`).join('')
    : '—';
}

function renderStats(d) {
  if (!d.available) {
    $('metricsTable').querySelector('tbody').innerHTML =
      '<tr><td>请先运行 python -m src.evaluate 生成实验结果</td></tr>';
    return;
  }
  const cols = [
    ['hits@1', 'Hits@1'], ['mrr@3', 'MRR@3'], ['hallucination', '幻觉率'],
    ['abstention', '弃答率'], ['answer_precision', '回答精确率'],
    ['safe_utility', '安全效用'], ['avg_nodes', '平均节点']
  ];
  $('metricsTable').querySelector('thead').innerHTML =
    '<tr><th>系统配置</th>' + cols.map(c => `<th>${c[1]}</th>`).join('') + '</tr>';
  $('metricsTable').querySelector('tbody').innerHTML =
    Object.entries(d.main).map(([k, v]) =>
      `<tr><td class="method">${v.label}</td>` +
      cols.map(c => `<td>${c[0] === 'avg_nodes' ? num(v.metrics[c[0]]) : pct(v.metrics[c[0]])}</td>`).join('') +
      '</tr>').join('');
}

async function run() {
  $('run').disabled = true;
  $('run').textContent = '推理中…';
  try {
    const res = await fetch('/api/query', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ qid: $('qid').value, preset: $('preset').value })
    });
    const r = await res.json();
    if (r.error) throw new Error(r.error);
    renderResult(r);
  } catch (e) {
    $('answerCard').className = 'answer-card blocked';
    $('answerCard').textContent = '请求失败：' + e.message;
  } finally {
    $('run').disabled = false;
    $('run').textContent = '开始推理';
  }
}

async function init() {
  try {
    const ex = await (await fetch('/api/examples')).json();
    examples = ex.examples;
    $('qid').innerHTML = examples.map(q =>
      `<option value="${q.qid}">${q.qid} · ${q.hops} 跳 · ${q.text}</option>`).join('');
    showQuery(examples[0]);
    $('qid').onchange = () => showQuery(examples.find(q => q.qid === $('qid').value));
    $('run').onclick = run;
    $('status').textContent = '后台在线';
    $('status').className = 'status online';
    const st = await (await fetch('/api/stats')).json();
    renderStats(st);
    run();
  } catch (e) {
    $('status').textContent = '后台不可用';
    $('status').className = 'status offline';
  }
}
init();
