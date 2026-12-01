import { labels, kindOf, explanation, filterOperators, registrationOrigin, sourceURL, eventDepth, escapeHTML as e } from './model.mjs';

const $ = selector => document.querySelector(selector);
import {parseSchema} from './schema.mjs';

const state = { index: null, scenarios: [], name: '', tab: 'signature', key: 'PrivateUse1', limit: 100, record: null, request: 0 };
const cache = new Map();
const tabs = [['signature', '签名与参数'], ['graph', '分发关系'], ['table', '注册与分发表'], ['source', '源码映射'], ['scenarios', '执行案例'], ['guide', '如何判断要不要实现']];
const badge = kind => `<span class="badge ${e(kind)}">${e(labels[kind] || kind)}</span>`;
const nativeURL = native => `https://github.com/pytorch/pytorch/blob/${encodeURIComponent(state.index.metadata.git_version || 'v2.13.0')}/aten/src/ATen/native/native_functions.yaml#L${native.line}`;

async function json(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.json();
}

async function shardJSON(shard) {
  if (typeof DecompressionStream === 'undefined') throw new Error('请使用支持 DecompressionStream 的现代浏览器读取压缩快照');
  const response = await fetch(`./data/ops/${shard}.json.gz`);
  if (!response.ok) throw new Error(`算子分片 ${shard}: HTTP ${response.status}`);
  // Some static hosts already serve .gz with Content-Encoding: gzip, which fetch
  // transparently decodes. Inspect the magic bytes to avoid double decompression.
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
    return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).json();
  }
  return JSON.parse(new TextDecoder().decode(bytes));
}

function toast(message) {
  $('#toast').textContent = message;
  $('#toast').classList.add('show');
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => $('#toast').classList.remove('show'), 2500);
}

function navigate(name = state.name, tab = state.tab) {
  const hash = new URLSearchParams({ op: name, tab, key: state.key }).toString();
  if (location.hash.slice(1) !== hash) history.pushState(null, '', '#' + hash);
  loadRoute();
}

function renderList() {
  if (!state.index) return;
  const ops = filterOperators(state.index.operators, $('#search').value, $('#status').value, $('#composite-only').checked);
  $('#result-count').textContent = `${ops.length.toLocaleString()} 个算子`;
  $('#operator-list').innerHTML = ops.slice(0, state.limit).map(op => `<button class="op-item ${state.name === op.name ? 'active' : ''}" data-op="${e(op.name)}" ${state.name === op.name ? 'aria-current="true"' : ''}><span class="op-name">${e(op.name.slice(6))}</span><span class="op-caption">aten <span class="mini-status ${e(op.status)}">${e(labels[op.status])}</span></span></button>`).join('') || '<div class="empty">没有匹配的算子。<br>可尝试名称片段或清除筛选。</div>';
  $('#more').hidden = ops.length <= state.limit;
}

async function loadRoute() {
  if (!state.index) return;
  const params = new URLSearchParams(location.hash.slice(1));
  state.name = params.get('op') || 'aten::add.Tensor';
  state.tab = tabs.some(([id]) => id === params.get('tab')) ? params.get('tab') : 'signature';
  state.key = state.index.metadata.dispatch_keys.includes(params.get('key')) || params.get('key') === 'PrivateUse1' ? params.get('key') : 'PrivateUse1';
  renderList();
  const summary = state.index.operators.find(op => op.name === state.name);
  const request = ++state.request;
  if (!summary) {
    state.record = null;
    $('#detail').innerHTML = `<div class="empty"><h2>此快照没有这个重载</h2><p>${e(state.name)}</p><button data-op="aten::add.Tensor">查看 add.Tensor</button></div>`;
    return;
  }
  $('#detail').innerHTML = '<div class="loading">正在读取算子证据…</div>';
  try {
    if (!cache.has(summary.shard)) cache.set(summary.shard, shardJSON(summary.shard));
    const records = await cache.get(summary.shard);
    if (request !== state.request) return;
    state.record = records[state.name];
    if (!state.record) throw new Error('分片中缺少此算子，请重新导出数据');
    renderDetail();
  } catch (error) {
    cache.delete(summary.shard);
    if (request === state.request) $('#detail').innerHTML = `<div class="empty"><h2>无法加载算子详情</h2><p>${e(error.message)}</p><button data-retry>重新加载</button></div>`;
  }
}

function renderDetail() {
  const op = state.record;
  const meta = state.index.metadata;
  const row = op.computed.find(item => item.key === state.key);
  const family = op.name.split('.')[0];
  const siblings = state.index.operators.filter(item => item.name.split('.')[0] === family);
  document.title = `${op.name} · Dispatch Atlas`;
  $('#detail').innerHTML = `
    <p class="note">PyTorch ${e(meta.torch_version)} · ${meta.operator_count.toLocaleString()} 个 ATen 重载 · CPU 注册快照</p>
    <div class="operator-heading"><div><div class="eyebrow">ATEN / OPERATOR DETAIL</div><h2>${e(op.name)}</h2><p>查看 ATen schema、参数及返回值。此签名属于 Dispatcher 算子，不等同于 torch Python API 的签名。</p></div><button class="quiet" data-download>导出此算子 JSON</button></div>
    <div class="schema-box"><code>${e(op.schema)}</code><button class="copy-button" data-copy aria-label="复制算子 schema">复制</button></div>
    ${siblings.length > 1 ? `<div class="siblings"><span>同名重载</span>${siblings.map(item => `<button data-op="${e(item.name)}" class="${item.name === op.name ? 'selected' : ''}">${e(item.name.split('.').slice(1).join('.') || 'default')}</button>`).join('')}</div>` : ''}
    <div class="tabbar" role="tablist" aria-label="详情视图">${tabs.map(([id, label]) => `<button role="tab" aria-selected="${state.tab === id}" aria-controls="panel" id="tab-${id}" tabindex="${state.tab === id ? '0' : '-1'}" data-tab="${id}" class="${state.tab === id ? 'active' : ''}">${label}${id === 'scenarios' ? `<span>${state.scenarios.filter(item => item.operator === op.name).length}</span>` : ''}</button>`).join('')}</div>
    <section id="panel" role="tabpanel" aria-labelledby="tab-${state.tab}">
      ${state.tab === 'signature' ? renderSignature(op) : state.tab === 'graph' ? renderGraph(op, row) : state.tab === 'table' ? renderTables(op) : state.tab === 'source' ? renderSource(op) : state.tab === 'scenarios' ? renderScenarios(op) : renderGuide()}
    </section>
    <footer class="detail-footer"><span>真实运行时快照 · ${e(meta.torch_version)}</span><span>注册信息 ≠ 完整执行路径 ≠ 支持性承诺</span></footer>`;
}

function renderSignature(op) {
  const schema=parseSchema(op.schema);
  if(!schema)return '<p>无法拆分此签名，请查看上方原始 schema。</p>';
  return `<div class="section-heading"><div><h3>参数与返回值</h3><p>按快照中的 ATen schema 展示；默认值保留原文，未推测 Python 包装层的参数规则。</p></div></div>
    <div class="table-wrap"><table><thead><tr><th>参数名</th><th>类型与别名</th><th>默认值</th><th>传参方式</th></tr></thead><tbody>${schema.parameters.map(p=>`<tr><td><code>${e(p.name)}</code></td><td><code>${e(p.type)}</code></td><td><code>${e(p.default===null?'必需参数':p.default)}</code></td><td>${p.keyword?'仅关键字':'位置或关键字'}</td></tr>`).join('')}</tbody></table></div>
    <h4>返回值</h4>${schema.returns.length?`<ul>${schema.returns.map(r=>`<li><code>${e(r)}</code></li>`).join('')}</ul>`:'<p>无返回值。</p>'}
    <h4>如何读类型标记</h4><dl class="glossary"><dt>?</dt><dd>可选类型，可为 None。</dd><dt>[] / [N]</dt><dd>列表类型 / 带长度标记的列表类型。</dd><dt>Tensor(a) / Tensor(a!)</dt><dd>a 是存储别名标记；! 表示该参数涉及写入。返回值使用相同别名标记时，需要留意与输入共享存储的语义。</dd><dt>*</dt><dd>后续参数为仅关键字参数。</dd></dl>
    <p class="note">此页的注册证据来自独立 CPU 快照。实际 PrivateUse1 执行路径请到<a href="./?operator=${encodeURIComponent(op.name)}">调用链首页查找此算子</a>；没有采集到不代表不需要实现。</p>`;
}

function renderGraph(op, row) {
  const keys = [...new Set([state.key, 'CPU', 'PrivateUse1', 'AutogradPrivateUse1', 'BackendSelect'])];
  const delegate = op.native?.fields?.structured_delegate;
  return `<div class="section-heading"><div><h3>同一个算子，不同的分发入口</h3><p>每条横线代表独立的表项映射，不代表按上下顺序执行。</p></div><label class="key-picker">关注的 dispatch key<select id="key-select">${[...new Set(['PrivateUse1', 'CPU', ...state.index.metadata.dispatch_keys])].map(key => `<option ${key === state.key ? 'selected' : ''}>${e(key)}</option>`).join('')}</select></label></div>
    <div class="graph-board"><div class="graph-legend"><span>● 算子</span><span>◇ Dispatch key</span><span>▣ 有效入口</span><span class="legend-evidence">证据：_dispatch_dump_table</span></div><div class="graph-root"><span>OPERATOR</span><strong>${e(op.name)}</strong><small>相同 schema · 多个 dispatch key</small></div>
    <div class="graph-branches">${keys.map(key => {
      const item = op.computed.find(entry => entry.key === key);
      const origin = registrationOrigin(item, op.registrations);
      const kind = kindOf(item);
      return `<button data-key="${e(key)}" class="graph-row ${key === state.key ? 'focused' : ''}" aria-pressed="${key === state.key}"><span class="key-node">${e(key)}</span><span class="graph-edge"><span>表项映射</span><svg viewBox="0 0 100 16" preserveAspectRatio="none" aria-hidden="true"><path d="M0 8H96M90 3L97 8L90 13"/></svg></span><span class="impl-node ${kind}">${badge(kind)}<strong>${e(origin?.key || (item ? item.kind : '此 key 没有有效表项'))}</strong><small>${item ? item.fallthrough ? '跳过此层，不执行计算' : '点击查看该入口的依据' : '实际调用是否到达此处需结合上下文'}</small></span></button>`;
    }).join('')}</div></div>
    <div class="assessment"><div class="assessment-top"><h3>${e(state.key)}：如何理解这个表项</h3>${badge(kindOf(row))}</div><p>${e(explanation(row, state.key))}</p>${row ? `<code class="evidence-line">${e(row.description)}</code>` : '<p class="muted">依据：当前算子的完整 computed table 中没有此 key。</p>'}<button class="text-button" data-tab="table">查看完整分发表</button></div>
    ${delegate ? `<div class="delegate-card"><span class="eyebrow">STRUCTURED DELEGATE · 源码声明</span><h3>${e(op.name)} <span aria-hidden="true">→</span> <button class="text-button" data-op="aten::${e(delegate)}">aten::${e(delegate)}</button></h3><p>native_functions.yaml 声明了 structured delegate。它是代码生成关系，不等价于已经观测到的 eager 子算子调用。</p><a href="${nativeURL(op.native)}" target="_blank" rel="noreferrer">查看对应源码声明</a></div>` : ''}
    <div class="note"><strong>Composite 依赖图尚未自动推断</strong><p>分发表能证明入口来源，不能列出函数体里的所有调用。查看“源码映射”定位实现，或查看“执行案例”中的已观测 CPU 事件。</p></div>`;
}

function sourceLink(description) {
  const url = sourceURL(description, state.index.metadata.git_version || 'v2.13.0');
  return url ? `<a href="${e(url)}" target="_blank" rel="noreferrer">源码</a>` : '<span class="muted">构建产物 / 未映射</span>';
}

function renderTables(op) {
  return `<div class="section-heading"><div><h3>直接注册与有效分发表</h3><p>注册表说明“注册了什么”；有效分发表说明“每个 key 对应什么”。</p></div><label class="table-search">筛选 key<input id="table-filter" type="search" placeholder="如 CPU、Composite"></label></div>
    <h4>直接注册 <span class="count">${op.registrations.length}</span></h4><div class="table-wrap"><table><thead><tr><th>Dispatch key</th><th>属性</th><th>注册位置与签名</th><th>来源</th></tr></thead><tbody>${op.registrations.map(reg => `<tr data-filter-row="${e(reg.key.toLowerCase())}"><td><code>${e(reg.key)}</code></td><td>${reg.alias ? '<span class="badge composite">alias key</span>' : '<span class="badge direct">具体 key</span>'}${reg.inactive ? '<span class="badge missing">inactive</span>' : ''}</td><td class="source-cell">${e(reg.description)}</td><td>${sourceLink(reg.description)}</td></tr>`).join('')}</tbody></table></div>
    <h4>有效分发表 <span class="count">${op.computed.length}</span></h4><div class="table-wrap"><table><thead><tr><th>Dispatch key</th><th>PyTorch 分类</th><th>有效入口依据</th><th>来源</th></tr></thead><tbody>${op.computed.map(row => `<tr data-filter-row="${e(row.key.toLowerCase())}" class="${row.key === state.key ? 'highlight' : ''}"><td><button class="text-button mono" data-key="${e(row.key)}">${e(row.key)}</button></td><td>${row.fallthrough ? '<span class="badge fallthrough">fallthrough</span>' : ''}<span>${e(row.kind)}</span></td><td class="source-cell">${e(row.description)}</td><td>${sourceLink(row.description)}</td></tr>`).join('')}</tbody></table></div>
    <p class="muted" id="table-filter-status" role="status"></p><details><summary>原始 _dispatch_dump 输出</summary><pre>${e(op.raw_dump)}</pre></details><details><summary>原始 _dispatch_dump_table 输出</summary><pre>${e(op.raw_table)}</pre></details>`;
}

function renderSource(op) {
  const native = op.native;
  if (!native) return '<div class="empty"><h3>未匹配到 native_functions.yaml 条目</h3><p>此算子可能由代码生成或其他注册方式提供。请查看注册表和原始 dump，不能据此认定它没有实现。</p></div>';
  return `<div class="section-heading"><div><h3>对应版本的源码元数据</h3><p>来自 wheel 内置的 native_functions.yaml，仅展示显式声明，不猜测 torchgen 默认规则。</p></div><a class="button-link" href="${nativeURL(native)}" target="_blank" rel="noreferrer">在 GitHub 查看声明</a></div>
    <div class="source-location"><span class="eyebrow">SOURCE LOCATION</span><code>aten/src/ATen/native/native_functions.yaml:${native.line}</code></div>
    <h4>声明的实现映射</h4>${native.dispatch.length ? `<div class="table-wrap"><table><thead><tr><th>Dispatch key</th><th>C++ 实现名称</th></tr></thead><tbody>${native.dispatch.map(row => `<tr><td><code>${e(row.key)}</code></td><td><code>${e(row.implementation)}</code></td></tr>`).join('')}</tbody></table></div>` : '<p class="note">此条目没有显式 dispatch 映射。默认规则和生成的注册请以实际 dump 为准。</p>'}
    <h4>代码生成属性</h4><dl class="metadata-grid">${Object.entries(native.fields).map(([key, value]) => `<dt>${e(key)}</dt><dd>${key === 'structured_delegate' ? `<button class="text-button" data-op="aten::${e(value)}">aten::${e(value)}</button>` : e(value)}</dd>`).join('') || '<dt>显式属性</dt><dd>未提取到相关字段</dd>'}</dl>
    <details open><summary>原始 YAML 条目（含相邻注释）</summary><pre>${e(native.raw)}</pre></details><div class="note"><strong>注册位置与实现位置不同</strong><p>RegisterCPU、RegisterComposite 等文件通常是构建时生成的注册胶水。上面的函数名可用于搜索同版本 C++ 源码；本页不把生成文件伪装成仓库里可直接访问的源码链接。</p></div>`;
}

function renderScenarios(op) {
  const own = state.scenarios.filter(item => item.operator === op.name);
  return `<div class="section-heading"><div><h3>真实 CPU 执行案例</h3><p>这些是 Profiler 记录的事件嵌套，不能作为 PrivateUse1 的执行证明。</p></div><span class="badge direct">CPU 观测</span></div>
    ${own.length ? own.map(scenario => `<article class="scenario"><div class="scenario-head"><h4>${e(scenario.title)}</h4><span class="badge other">${scenario.events.length} 个事件</span></div><p class="muted">${e(scenario.context)}</p><pre>${e(scenario.inputs)}\n${e(scenario.expression)}</pre><div class="event-tree" role="list">${scenario.events.map(event => {
      const depth = eventDepth(event, scenario.events);
      return `<div role="listitem" class="event" style="--depth:${depth}"><span class="event-branch" aria-hidden="true">${depth ? '└' : '●'}</span><button class="text-button mono" data-event="${e(event.name)}">${e(event.name)}</button><span class="event-shapes">${e(JSON.stringify(event.shapes))}</span><span class="sr-only">嵌套层级 ${depth}</span></div>`;
    }).join('')}</div><p class="note">${e(scenario.limitations)}</p></article>`).join('') : '<div class="empty"><h3>此重载尚无执行案例</h3><p>当前快照保留完整注册信息，但没有为每个算子生成合法输入。这里不会用示意数据代替真实执行。</p></div>'}
    <h4>浏览全部 ${state.scenarios.length} 个场景</h4><div class="scenario-links">${state.scenarios.map(item => `<button data-scenario-op="${e(item.operator)}"><strong>${e(item.title)}</strong><code>${e(item.operator)}</code></button>`).join('')}</div><p class="muted">点击事件名称会搜索同名重载，不会擅自认定事件属于哪个重载。</p>`;
}

function renderGuide() {
  return `<div class="section-heading"><div><h3>从“有没有注册”走到“要实现什么”</h3><p>先固定目标调用和后端，再判断当前路径缺在哪里。</p></div></div><div class="guide-grid">
    <article><span class="eyebrow">TARGET</span><h4>固定实际场景</h4><p>记录重载、device、dtype、shape、stride、参数、梯度模式，以及 eager / compile。一个 Python API 可能对应多个重载和分支。</p></article>
    <article><span class="eyebrow">ENTRY</span><h4>查看有效入口</h4><p>在“分发关系”选择 PrivateUse1，并查看 AutogradPrivateUse1 和 BackendSelect 等相关表项。图中的分支不是固定优先级顺序。</p></article>
    <article><span class="eyebrow">DEPENDENCY</span><h4>检查下层依赖</h4><p>Composite 入口不等于完整支持。定位源码中的子算子、out 重载、分配和复制需求；检查后端是否覆盖实际会执行的依赖。</p></article>
    <article><span class="eyebrow">VERIFY</span><h4>在目标后端验证</h4><p>执行最小案例检查结果、别名和原地写入；训练需另验反向。CPU 案例可辅助理解，但 CPU 实现可能覆盖其他后端会使用的组合路径。</p></article></div>
    <h4>常见分发表概念</h4><dl class="glossary"><dt>CompositeImplicitAutograd</dt><dd>组合实现通常通过内部算子构建自动求导行为。能否复用依赖其内部操作和后端能力。</dd><dt>CompositeExplicitAutograd</dt><dd>组合实现与显式求导处理分离。存在前向入口不代表反向已经支持。</dd><dt>CompositeExplicitAutogradNonFunctional</dt><dd>另一类 Composite 注册，常与生成的非 functional 行为相关；需要结合实际源码和 structured delegate 检查，不要直接合并为“无需适配”。</dd><dt>Backend fallback</dt><dd>某个 key 的通用处理器；不一定把计算搬到 CPU。</dd><dt>Fallthrough</dt><dd>跳过这一层，不提供计算实现。</dd><dt>CPU DispatchStub</dt><dd>部分 CPU kernel 内部还有指令集相关实现选择。这不是 ATen Dispatcher 的同一层，本版不展示这部分运行选择。</dd></dl>
    <div class="note"><strong>本快照不提供一个无条件的“必须实现算子清单”</strong><p>“无表项”是证据；“必须实现”是基于目标场景的工程决策。性能优化、前向功能和训练支持也应分别评估。</p></div>
    <p class="reference-links"><a href="https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/core/dispatch/OperatorEntry.cpp" target="_blank" rel="noreferrer">2.13.0 分发表计算源码</a><a href="https://github.com/pytorch/pytorch/blob/v2.13.0/aten/src/ATen/core/dispatch/Dispatcher.h" target="_blank" rel="noreferrer">Dispatcher 源码</a></p>`;
}

document.addEventListener('click', async event => {
  if (event.target.closest('.skip')) { event.preventDefault(); $('#detail').focus(); return; }
  const target = event.target.closest('button');
  if (!target) return;
  if (target.dataset.op) navigate(target.dataset.op);
  else if (target.dataset.tab) navigate(state.name, target.dataset.tab);
  else if (target.dataset.key) { state.key = target.dataset.key; navigate(state.name, 'graph'); }
  else if (target.dataset.scenarioOp) navigate(target.dataset.scenarioOp, 'scenarios');
  else if (target.dataset.event) {
    $('#search').value = target.dataset.event;
    $('#status').value = 'all'; $('#composite-only').checked = false;
    state.limit = 100; renderList(); $('#search').focus();
    toast('已搜索同名算子；Profiler 事件未提供重载信息');
  } else if (target.hasAttribute('data-retry')) loadRoute();
  else if (target.hasAttribute('data-copy')) {
    try { await navigator.clipboard.writeText(state.record.schema); toast('Schema 已复制'); }
    catch { toast('浏览器未允许复制，可直接选择 schema 文本'); }
  } else if (target.hasAttribute('data-download')) {
    const blob = new Blob([JSON.stringify({metadata: state.index.metadata, operator: state.record}, null, 2)], {type: 'application/json'});
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a'); anchor.href = url; anchor.download = state.name.replaceAll(':', '_') + '.json'; anchor.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
});
document.addEventListener('change', event => {
  if (event.target.id === 'key-select') { state.key = event.target.value; navigate(); }
});
document.addEventListener('input', event => {
  if (event.target.id === 'table-filter') {
    const term = event.target.value.toLowerCase();
    let count = 0;
    document.querySelectorAll('[data-filter-row]').forEach(row => { row.hidden = !row.dataset.filterRow.includes(term); if (!row.hidden) count++; });
    $('#table-filter-status').textContent = `显示 ${count} 行`;
  }
});
for (const id of ['search', 'status', 'composite-only']) $( `#${id}`).addEventListener(id === 'search' ? 'input' : 'change', () => { state.limit = 100; renderList(); });
$('#more').addEventListener('click', () => { state.limit += 100; renderList(); });
window.addEventListener('hashchange', loadRoute);
window.addEventListener('popstate', loadRoute);
document.addEventListener('keydown', event => {
  if (event.key === '/' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement.tagName) && !$('#about').open) { event.preventDefault(); $('#search').focus(); }
  if (event.target.matches('[role="tab"]') && ['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) {
    event.preventDefault();
    const current = tabs.findIndex(([id]) => id === state.tab);
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 : (current + (event.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length;
    // Data is already in memory; render synchronously to retain keyboard focus.
    state.tab = tabs[next][0];
    history.replaceState(null, '', '#' + new URLSearchParams({op: state.name, tab: state.tab, key: state.key}));
    renderDetail(); $(`#tab-${state.tab}`).focus();
  }
});
$('#about-button').addEventListener('click', () => $('#about').showModal());
$('#close-about').addEventListener('click', () => $('#about').close());

async function start() {
  try {
    const [index, scenarios] = await Promise.all([json('./data/index.json'), json('./data/scenarios.json')]);
    if (index.metadata.format_version !== 1 || index.metadata.target_version !== '2.13.0') throw new Error('快照格式或 PyTorch 版本不匹配');
    state.index = index; state.scenarios = scenarios;
    const meta = index.metadata;
    $('#about-content').innerHTML = `<p>从干净的 CPU-only PyTorch 进程导出，未加载第三方 PrivateUse1 后端。所有表项是注册事实，实际支持范围另行验证。</p><dl class="metadata-grid"><dt>PyTorch</dt><dd>${e(meta.torch_version)}</dd><dt>Git commit</dt><dd><code>${e(meta.git_version)}</code></dd><dt>导出时间</dt><dd>${e(meta.generated_at)}</dd><dt>范围</dt><dd>${e(meta.scope)}</dd><dt>Python / 平台</dt><dd>${e(meta.python_version)} / ${e(meta.platform)}</dd><dt>native YAML SHA256</dt><dd><code>${e(meta.native_sha256)}</code></dd></dl><details><summary>构建配置</summary><pre>${e(meta.build_config)}</pre></details><p>网页仅读取静态 JSON；搜索与筛选均在本地浏览器执行。源码元数据归 PyTorch 贡献者所有。<a href="./data/PYTORCH_LICENSE.txt" target="_blank" rel="noreferrer">查看许可证</a></p>`;
    await loadRoute();
  } catch (error) {
    $('#result-count').textContent = '快照未加载';
    $('#detail').innerHTML = `<div class="empty"><h2>无法加载数据快照</h2><p>${e(error.message)}</p><p>请使用 <code>npm run dev</code> 启动 HTTP 服务，不要直接双击 HTML。若尚无数据，请先运行 scripts/export_snapshot.py。</p><button id="retry-start">重试</button></div>`;
    $('#retry-start').addEventListener('click', start);
  }
}
start();
