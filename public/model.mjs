export const labels = {
  composite: 'Composite 入口', missing: '无表项', direct: '直接实现',
  fallback: 'Backend fallback', fallthrough: 'Fallthrough', other: '其他表项',
};

export function kindOf(row) {
  if (!row) return 'missing';
  if (row.fallthrough) return 'fallthrough';
  if (['math kernel', 'default backend kernel'].includes(row.kind)) return 'composite';
  if (row.kind === 'backend fallback') return 'fallback';
  if (row.kind === 'kernel') return 'direct';
  return 'other';
}

export function explanation(row, key) {
  const kind = kindOf(row);
  const messages = {
    missing: `当前快照中 ${key} 没有有效表项。如果实际调用需要到达此 key，就需要补充实现或可用的替代路径；不能据此断言所有调用都会失败。`,
    composite: `${key} 存在 Composite 提供的入口。可以继续评估复用，但它内部依赖的算子、输入约束和训练语义仍需验证；这不是“后端已支持”的结论。`,
    direct: `${key} 对应直接 kernel 表项。它证明注册存在，不证明任意 dtype、layout 或参数均受支持。`,
    fallback: `${key} 使用 backend fallback。fallback 可能负责其他分发处理，不一定是 CPU 计算回退；请查看注册来源。`,
    fallthrough: `${key} 的表项为 fallthrough：此层跳过，让分发继续；它本身不是计算实现。`,
    other: `${key} 对应 ${row?.kind || '未知类型'}。保留 PyTorch 的原始分类，不将它自动判定为后端计算支持。`,
  };
  return messages[kind];
}

export function filterOperators(operators, query, status, compositeOnly) {
  const terms = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  return operators.filter(op => (status === 'all' || op.status === status)
    && (!compositeOnly || op.composites.length > 0)
    && terms.every(term => `${op.name} ${op.schema}`.toLowerCase().includes(term)));
}

export function registrationOrigin(row, registrations) {
  if (!row) return null;
  const location = row.description.match(/registered at (.*?)(?: \[|$)/)?.[1];
  return registrations.find(reg => !reg.inactive && reg.description.split(' :: ')[0] === `registered at ${location}`) || null;
}

export function sourceURL(description, ref) {
  const match = description.match(/registered at (.+):(\d+)(?:\s|$)/);
  if (!match) return null;
  let file = match[1].replaceAll('\\', '/');
  if (file.includes('/build/') || file.includes('/generated/')) return null;
  const root = '/pytorch/pytorch/';
  if (file.includes(root)) file = file.split(root).at(-1);
  else if (file.includes('/site-packages/torch/')) file = 'torch/' + file.split('/site-packages/torch/').at(-1);
  else if (!/^(aten|c10|torch)\//.test(file)) return null;
  return `https://github.com/pytorch/pytorch/blob/${encodeURIComponent(ref)}/${file.split('/').map(encodeURIComponent).join('/')}#L${match[2]}`;
}

export function eventDepth(event, events) {
  let depth = 0, parent = event.parent;
  const seen = new Set([event.id]);
  const byId = new Map(events.map(item => [item.id, item]));
  while (parent !== null && byId.has(parent) && !seen.has(parent)) {
    seen.add(parent); depth++; parent = byId.get(parent).parent;
  }
  return depth;
}

export function escapeHTML(value) {
  return String(value ?? '').replace(/[&<>"']/g, char => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[char]));
}
