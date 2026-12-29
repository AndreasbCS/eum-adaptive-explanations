// Test the real standalone inspector against an exported natural-dialogue trace.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('adaptive_explanations/web/static/inspector.html','utf8');
const trace=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
class Element{
 constructor(tag='div'){Object.assign(this,{tag,children:[],attrs:{},style:{},dataset:{},clientWidth:760,scrollHeight:0,scrollTop:0,scrollLeft:0,listeners:{},textContent:'',value:'',hidden:false,disabled:false,className:''});}
 append(...items){this.children.push(...items);}
 replaceChildren(...items){this.children=[...items];}
 setAttribute(k,v){this.attrs[k]=String(v);}
 addEventListener(k,f){this.listeners[k]=f;}
 get lastElementChild(){return this.children.at(-1);}
}
const ids=Object.fromEntries([...html.matchAll(/\bid="([^"]+)"/g)].map(m=>[m[1],new Element()]));
const document={getElementById:id=>ids[id],createElement:tag=>new Element(tag),createElementNS:(ns,tag)=>new Element(tag),createTextNode:text=>String(text)};
const ctx=vm.createContext({document,window:{addEventListener(){}},console,URLSearchParams,location:{search:''},setInterval:()=>0,
 fetch:async()=>({ok:true,json:async()=>({sessions:[],heads:{}})})});
require('./page_scripts.cjs')(html, ctx);
function descendants(e){return [e,...e.children.flatMap(n=>typeof n==='object'?descendants(n):[])];}
(async()=>{
 await new Promise(r=>setImmediate(r));
 await ids.file.onchange({target:{files:[{name:'feedback.json',text:async()=>JSON.stringify(trace)}],value:'x'}});
 const labels=new Set();
 for(let i=0;i<=trace.turns.length;i++){
  ids.timeline.children[i].onclick();
  const state=i?trace.turns[i-1]:trace.initial;
  const nodes=descendants(ids.graph).filter(e=>e.attrs['data-argument']);
  const edges=descendants(ids.graph).filter(e=>e.attrs['data-relation']);
  const edgeLabels=descendants(ids.graph).filter(e=>e.attrs['data-edge-label']);
  assert.deepStrictEqual(nodes.map(n=>n.attrs['data-argument']).sort(),state.active.slice().sort());
  assert.deepStrictEqual(edges.map(e=>[e.attrs['data-relation'],e.attrs['data-source'],e.attrs['data-target']].join('|')).sort(),
   [...state.attacks.map(e=>['attack',...e].join('|')),...state.supports.map(e=>['support',...e].join('|'))].sort());
  for(const e of edges){
   const dep=e.attrs['data-dependency'];
   assert.notEqual(dep,'—');
   assert(edgeLabels.some(n=>n.attrs['data-edge-label']===dep&&n.attrs['data-source']===e.attrs['data-source']&&n.attrs['data-target']===e.attrs['data-target']&&n.textContent===dep));
   assert.strictEqual(e.children.find(n=>n.tag==='path').attrs.stroke,e.attrs['data-relation']==='attack'?'#b6434b':'#21805e');
   labels.add(dep);
  }
  assert.strictEqual(ids.timeline.children[i].attrs['aria-current'],'step');
 }
 assert.deepStrictEqual([...labels].sort(),['KU','UN','RN','PU','NU','DK','PEN','NEP'].sort());
 console.log('PASS: standalone inspector renders exact nodes, edges, directions, labels and historical selections for all eight dependencies.');
})().catch(err=>{console.error(err);process.exitCode=1;});
