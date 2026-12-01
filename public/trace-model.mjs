export function validatePackage(data) {
  const fail = message => { throw new Error(message); };
  if (data?.format !== 'dispatch-atlas-trace' || data.version !== 2 || data.metadata?.torch_version !== '2.13.0') fail('需要 PyTorch 2.13.0 的追踪包（数据格式 2）');
  if (!Array.isArray(data.cases) || !data.cases.length || data.cases.length > 500) fail('案例数量无效');
  const ids = new Set(); let total = 0;
  for (const c of data.cases) {
    if (typeof c.id !== 'string' || ids.has(c.id)) fail('案例 ID 无效或重复');
    ids.add(c.id);
    for (const field of ['name', 'backend', 'profile', 'policy', 'outcome']) if (typeof c[field] !== 'string') fail('案例字段缺失');
    if (!Array.isArray(c.events) || (total += c.events.length) > 100000) fail('事件数量超过上限');
    const seen = new Map();
    for (const e of c.events) {
      if (!Number.isSafeInteger(e.id) || seen.has(e.id)) fail('事件 ID 无效');
      if (e.parent !== null && !seen.has(e.parent)) fail('父事件必须先于子事件');
      for (const field of ['op', 'key', 'kind', 'boundary', 'status']) if (typeof e[field] !== 'string') fail('事件字段缺失');
      const depth = e.parent === null ? 0 : seen.get(e.parent) + 1;
      if (depth > 256) fail('调用树过深');
      seen.set(e.id, depth);
    }
  }
  return data;
}

export function demands(cases) {
  const result = new Map();
  for (const c of cases) for (const e of c.events) {
    if (e.key !== 'PrivateUse1' || e.inside_cpu_fallback || !(e.gap || e.boundary === 'fallback')) continue;
    if (!result.has(e.op)) result.set(e.op, {op: e.op, blocked: new Set(), fallback: new Set()});
    result.get(e.op)[e.gap ? 'blocked' : 'fallback'].add(c.id);
  }
  return [...result.values()].sort((a, b) => b.blocked.size - a.blocked.size || a.op.localeCompare(b.op));
}

// Only explicit scenario variants are related; event overlap alone is not evidence.
const variantPairs = [
  ['reshape-contiguous','reshape-transposed'],
  ['flatten','flatten-transposed'],
  ['add','add-broadcast'],
  ['add','add-scalar'],
];
export function relatedCases(cases, current) {
  const conditions = c => c.context?.inputs && JSON.stringify({
    expression:c.context.expression, setup:c.context.setup, mode:c.context.mode,
    parameters:c.context.parameters,
    inputs:c.context.inputs.map(({name,shape,stride,dtype,requires_grad,storage_offset,layout})=>({name,shape,stride,dtype,requires_grad,storage_offset,layout}))
  });
  const sameConditions = c => conditions(current) && conditions(c) === conditions(current);
  const result = [];
  for (const c of cases) {
    if (c.id === current.id) continue;
    let title, reason;
    if (c.name === current.name && sameConditions(c)) {
      if (current.backend !== 'cpu' && c.backend === 'cpu' && c.profile === 'foundation' && c.policy === 'strict') {
        title='查看 CPU 路径'; reason='相同脚本与输入规格；CPU 路径不代表后端实现要求。';
      } else if (current.backend === 'cpu' && c.backend === 'atlas-reference' && c.profile === 'foundation' && c.policy === 'strict') {
        title='查看 PrivateUse1 路径'; reason='相同脚本与输入规格，使用基础注册与严格模式。';
      } else if (current.backend === 'atlas-reference' && c.backend === current.backend && c.policy === current.policy && c.profile !== current.profile) {
        title=c.profile === 'foundation' ? '查看基础注册路径' : `查看${c.implementation?.title || c.profile}后的路径`;
        reason=`相同输入与策略。额外注册：${c.implementation?.ops?.join('、') || '无'}。参考实现借助主机计算。`;
      } else if (current.backend === 'atlas-reference' && c.backend === current.backend && c.profile === current.profile && [current.policy,c.policy].sort().join() === 'explore,strict') {
        title=c.policy === 'explore' ? '查看允许 CPU 回退的路径' : '查看严格模式路径';
        reason='相同输入与注册配置，切换回退策略；回退不等于后端计算实现。';
      }
    } else if (c.backend === current.backend && c.profile === current.profile && c.policy === current.policy && (variantPairs.some(pair=>pair.includes(current.name) && pair.includes(c.name)) || c.context?.variant_of===current.name || current.context?.variant_of===c.name || (current.context?.variant_of && current.context.variant_of===c.context?.variant_of))) {
      title='输入变体：' + (c.context?.title || c.name);
      reason='保持后端配置；具体输入与脚本差异见各案例的采集上下文。';
    }
    if (title) result.push({case:c,title,reason});
  }
  return result;
}

export function normalizeSearch(text) {
  return text.toLowerCase().replace(/\b(?:torch(?:\.ops\.aten|\.nn\.functional)?|nn\.functional|f|aten|x|y)(?:::|\.)/g,'')
    .replace(/[_\-.:()\[\],]/g,' ').replace(/\s+/g,' ').trim();
}
function containsTerm(text, term) {
  if (/^[a-z0-9]+$/.test(term)) return text.split(/[^a-z0-9]+/).includes(term);
  return text.includes(term);
}
export function matchingCases(cases, query = '', group = '', backend = '', scope = 'entry') {
  const normalized = normalizeSearch(query), terms = normalized.split(/\s+/).filter(Boolean);
  const candidates = cases.filter(c => (!group || c.context?.group === group) && (!backend || c.backend === backend));
  const results = candidates.map((c,index)=>{
    const name=normalizeSearch(c.name),title=normalizeSearch(c.context?.title || '');
    const text=normalizeSearch(scope === 'chain' ? c.events.map(e=>e.op).join(' ') : `${c.name} ${c.context?.title || ''} ${c.context?.expression || ''}`);
    const match=terms.every(term=>containsTerm(text,term)) || (!!normalized && [name,title].some(t=>t.replaceAll(' ','')===normalized.replaceAll(' ','')) && scope==='entry');
    const prefix = terms.every(term=>containsTerm(text,term) || (term.length>=3 && text.split(/[^a-z0-9]+/).some(word=>word.startsWith(term))));
    return {c,index,match,prefix,rank:name===normalized ? 0 : title===normalized ? 1 : 2};
  });
  const exact = results.some(r=>r.match);
  return results.filter(r=>exact ? r.match : r.prefix).sort((a,b)=>a.rank-b.rank || a.index-b.index).map(r=>r.c);
}

export function ancestorClosure(events, predicate) {
  const byId = new Map(events.map(e => [e.id,e])), visible = new Set();
  for (const event of events.filter(predicate)) {
    let e = event;
    while (e && !visible.has(e.id)) { visible.add(e.id); e = byId.get(e.parent); }
  }
  return visible;
}
