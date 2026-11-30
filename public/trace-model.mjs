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

export function matchingCases(cases, query = '', group = '', backend = '') {
  const terms = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  return cases.filter(c => (!group || c.context?.group === group) && (!backend || c.backend === backend)
    && terms.every(term => `${c.name} ${c.context?.title || ''} ${c.context?.group || ''} ${c.context?.expression || ''} ${c.events.map(e => e.op).join(' ')}`.toLowerCase().includes(term)));
}

export function ancestorClosure(events, predicate) {
  const byId = new Map(events.map(e => [e.id,e])), visible = new Set();
  for (const event of events.filter(predicate)) {
    let e = event;
    while (e && !visible.has(e.id)) { visible.add(e.id); e = byId.get(e.parent); }
  }
  return visible;
}
