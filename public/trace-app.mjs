import {validatePackage, demands, relatedCases, matchingCases, ancestorClosure} from './trace-model.mjs';
import {help,tip,installTips} from './trace-help.mjs';
const $ = id => document.getElementById(id);
const node = (tag, text, cls) => { const n = document.createElement(tag); if (text !== undefined) n.textContent = text; if (cls) n.className = cls; return n; };
let data, current, selectedEvent;
const returnTrail = [];
const label = c => `${c.context?.title || c.name} (${c.name}) · ${c.backend} / ${c.profile} / ${c.policy} · ${c.outcome === 'ok' ? '通过' : '失败'}`;
function route() {
  if (!current) return;
  const params = new URLSearchParams({case:current.id});
  if (selectedEvent !== undefined) params.set('event',selectedEvent);
  history.replaceState(null,'','#'+params);
}
function filterTree(predicate, description) {
  if (!current) return;
  const visible = predicate ? ancestorClosure(current.events,predicate) : new Set(current.events.map(e=>e.id));
  for (const el of $('tree').querySelectorAll('details[data-event]')) {
    el.hidden = !visible.has(Number(el.dataset.event));
    if (predicate && !el.hidden) el.open = true;
  }
  $('tree-status').textContent = `${description} · 显示 ${visible.size} / ${current.events.length} 个事件${predicate ? '（保留祖先上下文）' : ''}`;
}
function fillCatalog(preferred, keepTrail = false) {
  if (!keepTrail) returnTrail.length = 0;
  const cases = matchingCases(data.cases,$('case-search').value,$('group-filter').value,$('backend-filter').value,$('search-scope').value);
  $('search-hint').textContent = $('search-scope').value === 'chain' ? '仅匹配实际执行过的链内算子；未执行的依赖不会命中。' : '匹配案例名称与脚本入口，不混入内部依赖。';
  $('case').replaceChildren(); const groups = new Map();
  $('case-list').replaceChildren();
  const chosen = cases.some(c=>c.id === preferred) ? preferred : cases[0]?.id;
  for (const c of cases) {
    const group = c.context?.group || '其他';
    if (!groups.has(group)) { const g = node('optgroup'); g.label = group; groups.set(group,g); $('case').append(g); }
    const option = node('option',label(c)); option.value = c.id; option.selected = c.id === chosen; groups.get(group).append(option);
    const button=node('button',undefined,'case-result');button.dataset.case=c.id;button.setAttribute('aria-current',String(c.id===chosen));
    const state=c.outcome==='ok'?'ok':c.events.some(e=>e.gap)?'gap':'error';
    const config=c.backend==='cpu' ? help.cpu : c.profile==='foundation' ? help[c.policy] : `${c.implementation?.title || c.profile}：额外注册 ${c.implementation?.ops?.join('、') || '见采集上下文'}。使用严格模式，参考实现借助主机计算，不代表硬件原生支持。`;
    const small=node('small');small.append(tip(node('span',c.backend==='cpu' ? 'CPU 基线' : `PrivateUse1 · ${c.profile==='foundation' ? c.policy : c.profile}`),config,false),tip(node('span',{ok:'通过',gap:'缺口',error:'实现报错'}[state],'outcome-'+c.outcome),help[state],false));
    tip(button,help[state]+' '+config);
    button.append(node('strong',c.context?.title || c.name),node('code',c.name),small);
    button.addEventListener('click',()=>{returnTrail.length=0;$('case').value=c.id;renderCase();});$('case-list').append(button);
  }
  $('case').disabled = cases.length===0;
  if(chosen) $('case').value=chosen;
  else {const empty=node('option','无匹配案例');empty.value='';$('case').append(empty);$('case-list').append(node('p','没有匹配结果。可切换到“链内算子”，或清空分类与后端筛选。','empty-results'));}
  $('case-count').textContent = `${cases.length} / ${data.cases.length} 组运行`;
  renderCase();
}
function table(headers, rows) {
  const wrap = node('div', undefined, 'trace-table-wrap'), t = node('table', undefined, 'trace-table');
  const head = node('thead'), tr = node('tr'); headers.forEach(h => tr.append(tip(node('th', h),help[h]))); head.append(tr); t.append(head);
  const body = node('tbody'); rows.forEach(row => { const r = node('tr'); row.forEach(value => r.append(node('td', value))); body.append(r); }); t.append(body); wrap.append(t); return wrap;
}
function showEvent(event) {
  selectedEvent = event.id; route();
  const detail = $('event-detail'); detail.replaceChildren(node('h2', event.op));
  for (const [name, value] of [['入口', event.kind], ['Dispatch key', event.key], ['有效 keyset', event.keyset], ['TLS included', event.tls_included], ['TLS excluded', event.tls_excluded], ['表项类型', event.boundary], ['注册来源 key', event.origin_key], ['源码位置（脱敏）', event.origin], ['lookup / completion', `${event.selected ? 'selected' : 'not selected'} / ${event.status}`], ['事件 / 父事件', `${event.id} / ${event.parent ?? 'root'}`]]) {
    const p = node('div', undefined, 'trace-property'); p.append(tip(node('strong', name),help[name]), node('code', value ?? '未知')); detail.append(p);
  }
  if (event.inside_cpu_fallback) detail.append(node('p', event.key === 'PrivateUse1' ? '此事件是 CPU fallback 内部的后端基础设施路径；分配、拷贝等仍需要后端支持。' : '此事件位于 CPU fallback 内部，其 CPU 计算不计作 PrivateUse1 计算实现要求。', 'note'));
  if (event.inside_host_bridge) detail.append(node('p', '参考后端直接实现中的主机计算，仅用于演示。', 'note'));
  if (event.gap) detail.append(node('p', '实际 lookup 未成功。这是本次输入遇到的分发缺口。', 'note'));
  else if (event.status === 'error') detail.append(node('p','入口查找成功，但本次执行抛错；这不等同于缺少注册。请结合子调用及案例错误判断原因。','note'));
  const link = node('a', '查看 API 签名与算子信息（独立 CPU 快照）'); link.href = './operators.html#op=' + encodeURIComponent(event.op); detail.append(link);
  for (const button of $('tree').querySelectorAll('button')) button.setAttribute('aria-pressed', String(button.dataset.event === String(event.id)));
}
function captureLocation() {
  return {caseId:current.id,eventId:selectedEvent,filters:['case-search','group-filter','backend-filter','search-scope'].map(id=>[id,$(id).value])};
}
function navigateRelated(target, saved) {
  if (saved) for (const [id,value] of saved.filters) $(id).value=value;
  else {
    returnTrail.push(captureLocation());
    const matches=matchingCases(data.cases,$('case-search').value,$('group-filter').value,$('backend-filter').value,$('search-scope').value);
    if (!matches.some(c=>c.id===target.id)) {
      $('case-search').value='';$('group-filter').value='';$('backend-filter').value='';$('search-scope').value='entry';
    }
  }
  fillCatalog(target.id,true);
  const event=saved && current.events.find(e=>e.id===saved.eventId);
  if (event) showEvent(event);
  $('tree').focus({preventScroll:true});
}
function renderRelated() {
  const box=$('related-cases');box.replaceChildren();
  const links=current ? relatedCases(data.cases,current) : [];
  box.hidden=!current || (!links.length && !returnTrail.length);
  if (box.hidden) return;
  const heading=node('div',undefined,'related-heading');heading.append(node('strong','继续探索这条调用链'));
  if (returnTrail.length) {
    const back=node('button','返回上一条调用链');back.id='return-trace';
    back.addEventListener('click',()=>{const saved=returnTrail.pop();navigateRelated(data.cases.find(c=>c.id===saved.caseId),saved);});
    heading.append(back);
  }
  box.append(heading);
  const list=node('div',undefined,'related-links');
  const variants=node('details'), variantList=node('div',undefined,'related-links');
  const variantCount=links.filter(link=>link.case.name!==current.name).length;
  variants.append(node('summary',`查看输入条件变体（${variantCount}）`),variantList);
  for (const link of links) {
    const button=node('button');button.dataset.relatedCase=link.case.id;
    button.append(node('strong',link.title),node('small',link.reason));
    button.addEventListener('click',()=>navigateRelated(link.case));
    (link.case.name!==current.name && variantCount>3 ? variantList : list).append(button);
  }
  box.append(list);
  if(variantCount>3)box.append(variants);
}
function renderCase() {
  selectedEvent = undefined;
  current = data.cases.find(c => c.id === $('case').value);
  if (!current) {
    $('scenario-title').textContent='没有匹配场景';
    $('case-summary').textContent = '没有匹配案例，请调整搜索或筛选条件。';
    $('tree').replaceChildren(); $('event-detail').textContent = '没有匹配案例。';
    $('capabilities').replaceChildren(); $('tree-status').textContent = ''; renderRelated(); return;
  }
  $('scenario-title').textContent=current.context?.title || current.name;
  for(const button of $('case-list').querySelectorAll('button[data-case]')) button.setAttribute('aria-current',String(button.dataset.case===current.id));
  $('node-search').value = '';
  const summary = $('case-summary'), badges = node('div', undefined, 'trace-summary');
  [current.context?.expression || current.name, `${current.events.length} 个事件`, `执行：${current.outcome}`, `结果校验：${current.validation || '未执行'}`].forEach((s,i) => badges.append(tip(node('span', s),[null,help['事件数'],help[current.outcome==='ok'?'ok':current.events.some(e=>e.gap)?'gap':'error'],help['校验']][i])));
  summary.replaceChildren(badges);
  if(current.backend==='atlas-reference')summary.append(node('p',`实现配置：${current.implementation?.title || current.profile}；额外注册：${current.implementation?.ops?.join('、') || '无'}。`,'hint'));
  if(current.context?.variant_of)summary.append(node('p',`输入变体：${current.context.variant_axis} = ${current.context.variant_value}；参数：${JSON.stringify(current.context.parameters)}。`,'hint'));
  const inputs = node('details'); inputs.append(node('summary', '输入与采集上下文'), node('pre', JSON.stringify(current.context, null, 2))); summary.append(inputs);
  if (current.error) {
    const error = node('details'); error.append(node('summary', '查看本次运行错误'), node('pre', current.error.message, 'trace-error')); summary.append(error);
  }
  const tree = $('tree'), parents = new Map(); tree.replaceChildren(); $('expand').textContent = '收起全部';
  for (const e of current.events) {
    const d = node('details', undefined, 'trace-node ' + e.boundary + (e.status === 'error' ? ' failed' : '') + (e.inside_cpu_fallback || e.inside_host_bridge ? ' bridge' : '')); d.open = true; d.dataset.event = e.id;
    const s = node('summary'), b = node('button', e.op); b.type = 'button'; b.dataset.event = e.id; b.setAttribute('aria-pressed', 'false');
    b.append(node('small', `${e.kind} → ${e.key} · ${e.origin_key || e.boundary} · ${e.status}`));
    tip(b,e.gap ? help.gap : e.status==='error' ? help['失败传播'] : e.inside_cpu_fallback || e.inside_host_bridge ? help['灰色：回退或主机桥接内部'] : e.boundary==='composite' ? help.Composite : help['入口']);
    b.addEventListener('click', ev => { ev.preventDefault(); showEvent(e); }); s.append(b); d.append(s);
    (parents.get(e.parent) || tree).append(d); parents.set(e.id, d);
  }
  const first = current.events.find(e => e.gap) || [...current.events].reverse().find(e=>e.status==='error') || current.events[0];
  if (first) showEvent(first); else $('event-detail').textContent = '没有捕获到事件。';
  filterTree(null,'完整调用树');
  const capabilities = new Map();
  for (const e of current.events.filter(e => e.key === 'PrivateUse1')) {
    const signature = `${e.op} / ${e.boundary} / ${e.status} / ${!!e.inside_cpu_fallback}`;
    if (!capabilities.has(signature)) capabilities.set(signature, [e.op, e.origin_key || e.boundary, e.status, e.inside_cpu_fallback ? '回退基础设施' : '主路径']);
  }
  $('capabilities').replaceChildren(capabilities.size ? table(['算子', '入口来源', '执行状态', '范围'], [...capabilities.values()]) : node('p', '此案例没有实际到达 PrivateUse1，不能据 CPU 结果推导后端支持。'));
  renderRelated(); route();
}
function load(packageData, source) {
  data = validatePackage(packageData);
  const initial = new URLSearchParams(location.hash.slice(1));
  $('case-search').value = ''; $('backend-filter').value = '';
  $('group-filter').replaceChildren(); const all = node('option','全部分类'); all.value=''; $('group-filter').append(all);
  for (const group of new Set(data.cases.map(c=>c.context?.group).filter(Boolean))) { const o=node('option',group);o.value=group;$('group-filter').append(o); }
  const preferred = data.cases.find(c => c.backend === 'atlas-reference' && c.name === 'add' && c.profile === 'foundation' && c.policy === 'strict');
  $('metadata').textContent = JSON.stringify(data.metadata, null, 2);
  const gaps = demands(data.cases);
  $('demands').replaceChildren(gaps.length ? table(['算子', '阻塞案例数', 'fallback 案例数'], gaps.map(d => [d.op, d.blocked.size, d.fallback.size])) : node('p', '这些案例未观察到 PrivateUse1 缺口；未测试的算子状态仍未知。'));
  $('workbench').hidden = false; $('load-status').textContent = `${source} · ${new Set(data.cases.map(c=>c.name)).size} 种场景 / ${data.cases.length} 组运行`;
  fillCatalog(data.cases.some(c=>c.id === initial.get('case')) ? initial.get('case') : preferred?.id);
  const requestedOperator=new URLSearchParams(location.search).get('operator');
  if(requestedOperator && !initial.has('case')){$('search-scope').value='chain';$('case-search').value=requestedOperator;fillCatalog();}
  const event = initial.has('event') && current?.events.find(e=>e.id === Number(initial.get('event'))); if (event) showEvent(event);
}
$('case').addEventListener('change',()=>{returnTrail.length=0;renderCase();});
for (const id of ['case-search','group-filter','backend-filter','search-scope']) $(id).addEventListener(id === 'case-search' ? 'input' : 'change',event=>{if(!event.isComposing)fillCatalog();});
$('case-search').addEventListener('compositionend',()=>fillCatalog());
$('clear-filters').addEventListener('click',()=>{$('case-search').value='';$('group-filter').value='';$('backend-filter').value='';$('search-scope').value='entry';fillCatalog();});
$('node-search').addEventListener('input',()=>{const query=$('node-search').value.trim().toLowerCase();filterTree(query ? e=>`${e.op} ${e.key} ${e.origin_key || e.boundary}`.toLowerCase().includes(query) : null,query ? '查找结果' : '完整调用树');});
$('focus-error').addEventListener('click',()=>{if(!current)return;$('node-search').value='';filterTree(e=>e.gap || e.status==='error','失败路径');const e=current.events.find(e=>e.gap)||current.events.find(e=>e.status==='error');if(e)showEvent(e);});
$('reset-tree').addEventListener('click',()=>{$('node-search').value='';filterTree(null,'完整调用树');for(const d of $('tree').querySelectorAll('details'))d.open=true;$('expand').textContent='收起全部';});
$('copy-link').addEventListener('click',async()=>{try{await navigator.clipboard.writeText(location.href);$('tree-status').textContent='当前案例与选中事件的链接已复制。';}catch{$('tree-status').textContent='请从地址栏复制当前链路链接。';}});
$('expand').addEventListener('click', () => { const all = [...$('tree').querySelectorAll('details')]; const open = all.some(d => !d.open); all.forEach(d => d.open = open); $('expand').textContent = open ? '收起全部' : '展开全部'; });
for(const el of document.querySelectorAll('.tree-legend span')) {
  if(el.textContent==='灰色：回退内部')el.textContent='灰色：回退或主机桥接内部';
  tip(el,help[el.textContent]);
}
tip($('focus-error'),help['失败路径']);tip(document.querySelector('label[for="search-scope"]'),help['搜索范围']);
installTips();
try { const response = await fetch('./data/traces.json'); if (!response.ok) throw new Error(`HTTP ${response.status}`); load(await response.json(), '内置真实运行快照'); }
catch (error) { $('load-status').textContent = '调用链数据载入失败，请刷新重试。' + error.message; }
