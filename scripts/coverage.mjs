import {readFile,writeFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
export function coverageMarkdown(traces,index) {
  const cases=traces.cases, count=fn=>cases.filter(fn).length;
  return `| 数据 | 内容 |
| --- | --- |
| Dispatcher 运行快照 | ${new Set(cases.map(c=>c.name)).size} 种场景、${cases.length} 组运行、${cases.reduce((n,c)=>n+c.events.length,0).toLocaleString('en-US')} 个事件 |
| 运行配置 | ${count(c=>c.backend==='cpu')} 组 CPU 基线、${count(c=>c.backend==='atlas-reference'&&c.profile==='foundation'&&c.policy==='strict')} 组基础严格模式、${count(c=>c.backend==='atlas-reference'&&c.profile!=='foundation')} 组补充实现、${count(c=>c.policy==='explore')} 组受限 CPU 回退 |
| 运行结果 | ${count(c=>c.outcome==='ok')} 组通过 CPU 结果校验、${count(c=>c.events.some(e=>e.gap))} 组观察到查找缺口、${count(c=>c.outcome==='error'&&!c.events.some(e=>e.gap))} 组实现执行报错 |
| 算子信息快照 | ${index.operators.length.toLocaleString('en-US')} 个 ATen 重载、${index.operators.filter(c=>c.delegate).length} 条 structured delegate 声明 |
| 辅助 CPU Profiler 数据 | ${index.metadata.scenario_count} 个执行案例的事件树 |`;
}
if(process.argv[1]===fileURLToPath(import.meta.url)) {
  const traces=JSON.parse(await readFile(new URL('../public/data/traces.json',import.meta.url)));
  const index=JSON.parse(await readFile(new URL('../public/data/index.json',import.meta.url)));
  const path=new URL('../README.md',import.meta.url),readme=await readFile(path,'utf8');
  const pattern=/<!-- coverage:start -->[\s\S]*?<!-- coverage:end -->/;
  if(!pattern.test(readme))throw Error('Missing coverage markers');
  await writeFile(path,readme.replace(pattern,`<!-- coverage:start -->\n${coverageMarkdown(traces,index)}\n<!-- coverage:end -->`));
}
