export function validatePackage(data) {
  const fail = message => { throw new Error(message); };
  if (data?.format !== 'dispatch-atlas-trace' || data.version !== 2 || data.metadata?.torch_version !== '2.13.0') fail('需要 PyTorch 2.13.0 的 v2 追踪包');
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

export function compare(a, b) {
  const count = c => {
    const result = new Map();
    for (const e of c.events) {
      const key = `${e.op} · ${e.key} · ${e.boundary}`;
      result.set(key, (result.get(key) || 0) + 1);
    }
    return result;
  };
  const left = count(a), right = count(b);
  return [...new Set([...left.keys(), ...right.keys()])].map(key => ({key, a: left.get(key) || 0, b: right.get(key) || 0})).filter(r => r.a !== r.b);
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
