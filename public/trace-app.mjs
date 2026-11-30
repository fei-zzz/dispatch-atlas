import {validatePackage, demands, compare} from './trace-model.mjs';
const $ = id => document.getElementById(id);
const node = (tag, text, cls) => { const n = document.createElement(tag); if (text !== undefined) n.textContent = text; if (cls) n.className = cls; return n; };
let data, current;
const label = c => `${c.name} · ${c.backend} / ${c.profile} / ${c.policy}`;
function table(headers, rows) {
  const wrap = node('div', undefined, 'trace-table-wrap'), t = node('table', undefined, 'trace-table');
  const head = node('thead'), tr = node('tr'); headers.forEach(h => tr.append(node('th', h))); head.append(tr); t.append(head);
  const body = node('tbody'); rows.forEach(row => { const r = node('tr'); row.forEach(value => r.append(node('td', value))); body.append(r); }); t.append(body); wrap.append(t); return wrap;
}
function showEvent(event) {
  const detail = $('event-detail'); detail.replaceChildren(node('h2', event.op));
  for (const [name, value] of [['入口', event.kind], ['Dispatch key', event.key], ['有效 keyset', event.keyset], ['TLS included', event.tls_included], ['TLS excluded', event.tls_excluded], ['表项类型', event.boundary], ['注册来源 key', event.origin_key], ['注册来源', event.origin], ['lookup / completion', `${event.selected ? 'selected' : 'not selected'} / ${event.status}`], ['事件 / 父事件 / 线程', `${event.id} / ${event.parent ?? 'root'} / ${event.thread}`]]) {
    const p = node('div', undefined, 'trace-property'); p.append(node('strong', name), node('code', value ?? '未知')); detail.append(p);
  }
  if (event.inside_cpu_fallback) detail.append(node('p', event.key === 'PrivateUse1' ? '此事件是 CPU fallback 内部的后端基础设施路径；分配、拷贝等仍需要后端支持。' : '此事件位于 CPU fallback 内部，其 CPU 计算不计作 PrivateUse1 计算实现要求。', 'note'));
  if (event.inside_host_bridge) detail.append(node('p', '参考后端直接实现中的主机计算，仅用于演示。', 'note'));
  if (event.gap) detail.append(node('p', '实际 lookup 未成功。这是本次输入遇到的分发缺口。', 'note'));
  const link = node('a', '查看 v1 算子注册快照（不同构建）'); link.href = './#op=' + encodeURIComponent(event.op); detail.append(link);
  const raw = node('details'); raw.append(node('summary', '本次运行注册表原文'), node('pre', current.registry?.[event.op]?.raw_table || '未提供')); detail.append(raw);
  for (const button of $('tree').querySelectorAll('button')) button.setAttribute('aria-pressed', String(button.dataset.event === String(event.id)));
}
function renderComparison() {
  const target = data.cases.find(c => c.id === $('compare').value), box = $('comparison'); box.hidden = !target;
  if (!target) return;
  const rows = compare(current, target);
  box.replaceChildren(node('h2', '两次运行的事件计数差异'), node('p', '比较 op / key / 表项类型及出现次数。路径差异受输入、注册配置及提前失败影响，不能推导完整支持范围。', 'hint'), table(['事件签名', '当前案例', '对比案例'], rows.map(r => [r.key, r.a, r.b])));
  if (!rows.length) box.append(node('p', '事件计数相同；这不代表参数或执行顺序完全相同。'));
}
function renderCase() {
  current = data.cases.find(c => c.id === $('case').value);
  const summary = $('case-summary'), badges = node('div', undefined, 'trace-summary');
  [current.context?.expression || current.name, `${current.events.length} 个事件`, `执行：${current.outcome}`, `结果校验：${current.validation || '未执行'}`].forEach(s => badges.append(node('span', s)));
  summary.replaceChildren(badges);
  const inputs = node('details'); inputs.append(node('summary', '输入与采集上下文'), node('pre', JSON.stringify(current.context, null, 2))); summary.append(inputs);
  if (current.error) {
    const error = node('details'); error.append(node('summary', '查看本次运行错误'), node('pre', current.error.message, 'trace-error')); summary.append(error);
  }
  const tree = $('tree'), parents = new Map(); tree.replaceChildren(); $('expand').textContent = '收起全部';
  for (const e of current.events) {
    const d = node('details', undefined, 'trace-node' + (e.status === 'error' ? ' failed' : '') + (e.inside_cpu_fallback || e.inside_host_bridge ? ' bridge' : '')); d.open = true;
    const s = node('summary'), b = node('button', e.op); b.type = 'button'; b.dataset.event = e.id; b.setAttribute('aria-pressed', 'false');
    b.append(node('small', `${e.kind} → ${e.key} · ${e.boundary} · ${e.status}`));
    b.addEventListener('click', ev => { ev.preventDefault(); showEvent(e); }); s.append(b); d.append(s);
    (parents.get(e.parent) || tree).append(d); parents.set(e.id, d);
  }
  const first = current.events.find(e => e.gap) || current.events[0];
  if (first) showEvent(first); else $('event-detail').textContent = '没有捕获到事件。';
  const capabilities = new Map();
  for (const e of current.events.filter(e => e.key === 'PrivateUse1')) {
    const signature = `${e.op} / ${e.boundary} / ${e.status} / ${!!e.inside_cpu_fallback}`;
    if (!capabilities.has(signature)) capabilities.set(signature, [e.op, e.origin_key || e.boundary, e.status, e.inside_cpu_fallback ? '回退基础设施' : '主路径']);
  }
  $('capabilities').replaceChildren(capabilities.size ? table(['算子', '入口来源', '执行状态', '范围'], [...capabilities.values()]) : node('p', '此案例没有实际到达 PrivateUse1，不能据 CPU 结果推导后端支持。'));
  renderComparison();
}
function load(packageData, source) {
  data = validatePackage(packageData);
  for (const id of ['case', 'compare']) {
    $(id).replaceChildren(); if (id === 'compare') { const o = node('option', '不对比'); o.value = ''; $(id).append(o); }
    data.cases.forEach(c => { const o = node('option', label(c)); o.value = c.id; $(id).append(o); });
  }
  const preferred = data.cases.find(c => c.backend === 'atlas-reference' && c.name === 'add' && c.profile === 'foundation' && c.policy === 'strict');
  if (preferred) $('case').value = preferred.id;
  $('metadata').textContent = JSON.stringify(data.metadata, null, 2);
  const gaps = demands(data.cases);
  $('demands').replaceChildren(gaps.length ? table(['算子', '阻塞案例数', 'fallback 案例数'], gaps.map(d => [d.op, d.blocked.size, d.fallback.size])) : node('p', '这些案例未观察到 PrivateUse1 缺口；未测试的算子状态仍未知。'));
  $('workbench').hidden = false; $('load-status').textContent = `${source} · ${data.cases.length} 个案例`; renderCase();
}
$('case').addEventListener('change', renderCase); $('compare').addEventListener('change', renderComparison);
$('expand').addEventListener('click', () => { const all = [...$('tree').querySelectorAll('details')]; const open = all.some(d => !d.open); all.forEach(d => d.open = open); $('expand').textContent = open ? '收起全部' : '展开全部'; });
$('import').addEventListener('change', async ev => {
  const file = ev.target.files[0]; if (!file) return;
  try { if (file.size > 40 * 1024 * 1024) throw new Error('文件不能超过 40 MB'); load(JSON.parse(await file.text()), '本地：' + file.name); }
  catch (error) { $('load-status').textContent = '导入失败：' + error.message; }
  ev.target.value = '';
});
try { const response = await fetch('./data/traces-v2.json'); if (!response.ok) throw new Error(`HTTP ${response.status}`); load(await response.json(), '内置真实运行快照'); }
catch (error) { $('load-status').textContent = '内置追踪包尚不可用；可以导入本地采集的 v2 JSON。' + error.message; }
