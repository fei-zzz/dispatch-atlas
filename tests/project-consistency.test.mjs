import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync,existsSync} from 'node:fs';
const read=p=>readFileSync(new URL('../'+p,import.meta.url),'utf8');
test('homepage and compatibility entry share one workbench and valid local assets',()=>{
  const home=read('public/index.html').replace('<script type="module" src="./legacy-route.mjs"></script>','');
  assert.equal(home,read('public/traces.html'));
  for(const path of ['public/index.html','public/traces.html','public/operators.html']) {
    const html=read(path);
    for(const [,asset] of html.matchAll(/(?:src|href)="\.\/([^"#?]+)"/g))
      assert(existsSync(new URL('../public/'+asset,import.meta.url)),`${path}: ${asset}`);
  }
  assert(!/data-tip/.test(read('public/traces.html'))); // Dynamic tips bind after load.
});
test('documentation uses product-neutral descriptions, preserving data protocol versions',()=>{
  for(const file of ['README.md','trace/README.md','public/trace-help.mjs'])
    assert(!/\bv[12]\b(?!\.\d)/i.test(read(file)),file);
  assert(read('trace/README.md').includes('version=2'));
  assert(read('public/trace-app.mjs').includes("fetch('./data/traces.json')"));
});
