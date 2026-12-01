export const help = {
  gap:'本次输入执行到某个算子时，没有找到可用的分发表项，调用因此中断。先查看失败路径定位具体算子；这不是整个 Python API 的实现清单，失败后尚未执行的依赖仍未知。',
  ok:'本次输入运行完成。只说明此案例及当前配置可执行，不代表所有形状、dtype、训练模式均已支持；也可能使用 Composite 或 CPU 回退。',
  error:'执行抛错，但没有记录到分发表项缺失。可能是已注册实现中的未实现占位、参数限制或子调用异常；请查看具体错误。',
  cpu:'CPU 基线：使用同一采集构建在 CPU 上运行，便于理解执行路径，不能直接作为 PrivateUse1 必须实现的算子清单。',
  strict:'PrivateUse1 参考后端，foundation 基础注册，strict 严格模式：不启用通用 CPU 回退，用于暴露实际分发缺口。',
  explore:'PrivateUse1 参考后端，explore 模式：仅允许 sin.out 和 mm.out 进入 CPU 回退，其他算子由回退处理器明确拒绝。运行成功不等于后端原生实现。',
  'add-out':'PrivateUse1 参考后端，在基础注册之上补充 aten::add.out 演示实现，使用严格模式。参考实现借助主机计算，不是硬件内核。',
  Composite:'组合实现：通过调用其他算子完成操作。能否在后端复用取决于本次实际路径中的下层算子和基础设施是否可用。',
  '直接实现':'当前分发表项来自对应 key 的直接注册。直接注册不保证执行成功，也不保证使用设备原生计算。',
  '失败传播':'error 可能从子调用向父调用传播。多个失败节点不代表多个独立缺口；优先检查 missing 节点和最内层错误。',
  '灰色：回退或主机桥接内部':'灰色事件位于 CPU 回退或参考实现的主机桥接内部。内部 CPU 计算不是 PrivateUse1 计算实现要求；设备分配、拷贝仍可能需要后端支持。',
  '入口':'call 是进入算子分发；redispatch 是当前实现继续向后分发。它们是分发事件，不等同于 Python 函数调用或硬件内核启动。',
  'Dispatch key':'本次事件用于查找实现的分发 key。它与有效 keyset、线程局部状态及 redispatch 路径有关，不能只凭张量 device 推断。',
  '有效 keyset':'此事件记录的有效分发 key 集合；不是算子的注册列表，也不表示集合中的每个 key 都执行过。',
  'TLS included':'线程局部状态中额外纳入的 dispatch keys。影响该线程的分发上下文，不是后端已实现算子的列表。',
  'TLS excluded':'线程局部状态中暂时排除的 dispatch keys，用于控制分发层是否参与，例如避免重复进入包装层。',
  '表项类型':'本次查找到的表项分类：direct 直接注册、composite 组合实现、fallback 回退、missing 无可用表项。分类描述来源，不保证实现可执行。',
  '注册来源 key':'提供当前有效表项的注册来源。可能是 Autograd 或 Composite 等别名 key，因此可以与本次 Dispatch key 不同。',
  '源码位置（脱敏）':'快照记录的注册来源位置，已去除私人路径。可能指向生成的注册代码，不一定是实际计算内核的实现位置。',
  'lookup / completion':'selected 表示已找到入口；not selected 表示未选中。ok / error 表示执行完成状态。选中入口后仍可能抛错，不能将所有 error 当作注册缺失。',
  '事件 / 父事件':'编号只在本次运行内有效。父事件表示捕获到的嵌套分发关系；root 表示没有捕获到父事件。',
  '事件数':'统计捕获到的 call / redispatch 事件，包含重复调用及包装层，不是独立算子数量，也不是内核启动次数。',
  '校验':'cpu-reference-passed 表示本次结果通过与 CPU 参考值的校验；not-run 表示未完成结果校验。不能据此推导所有输入均正确。',
  '阻塞案例数':'在多少组已采集运行中观察到该算子的 PrivateUse1 查找缺口。同一运行内重复出现只计一次；不包含失败后未执行的分支。',
  'fallback 案例数':'在多少组已采集运行的主路径上观察到该算子的 PrivateUse1 回退入口。回退内部的事件不重复计入，回退不等于原生支持。',
  '失败路径':'只显示缺口、执行错误及其祖先节点。父节点可能只是传播子调用异常；使用“完整树”恢复全部事件。',
  '搜索范围':'案例入口匹配案例名称和脚本表达式；链内算子只匹配本次实际捕获的算子。搜索会同步更新左侧目录和运行案例。',
};

export function tip(element, text, focusable = true) {
  if (!text) return element;
  element.dataset.tip=text;
  element.classList.add('has-tip');
  if (focusable && !element.matches('button,input,select,a,summary')) element.tabIndex=0;
  return element;
}

export function installTips() {
  const box=document.createElement('div');box.id='trace-tooltip';box.role='tooltip';box.hidden=true;document.body.append(box);
  let active, timer;
  const hide=()=>{clearTimeout(timer);if(active) active.removeAttribute('aria-describedby');active=null;box.hidden=true;};
  const show=element=>{
    clearTimeout(timer);if(!element) return;
    if(active && active!==element) active.removeAttribute('aria-describedby');
    active=element;box.textContent=element.dataset.tip;box.hidden=false;element.setAttribute('aria-describedby',box.id);
    const r=element.getBoundingClientRect();
    box.style.left=Math.max(8,Math.min(r.left,innerWidth-box.offsetWidth-8))+'px';
    box.style.top=Math.max(8,r.bottom+box.offsetHeight+8<innerHeight ? r.bottom+8 : r.top-box.offsetHeight-8)+'px';
  };
  document.addEventListener('pointerover',e=>{const el=e.target.closest('[data-tip]');if(el)show(el);});
  document.addEventListener('pointerout',e=>{if(e.target.closest('[data-tip]') && !e.relatedTarget?.closest('[data-tip],#trace-tooltip'))timer=setTimeout(hide,180);});
  box.addEventListener('pointerenter',()=>clearTimeout(timer));box.addEventListener('pointerleave',hide);
  document.addEventListener('focusin',e=>{const el=e.target.closest('[data-tip]');if(el)show(el);else hide();});
  document.addEventListener('focusout',()=>{timer=setTimeout(hide,180);});
  document.addEventListener('keydown',e=>{if(e.key==='Escape')hide();});
  document.addEventListener('click',e=>{if(!e.target.closest('[data-tip],#trace-tooltip'))hide();});
  document.addEventListener('scroll',hide,true);window.addEventListener('resize',hide);
  new MutationObserver(()=>{if(active && !active.isConnected)hide();}).observe(document.getElementById('workbench'),{childList:true,subtree:true});
}
