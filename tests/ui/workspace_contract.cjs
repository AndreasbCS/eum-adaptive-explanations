// Optional simulated-DOM regression: node tests/ui/workspace_contract.cjs WORKSPACE.html FIXTURE.json
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync(process.argv[2],'utf8');
const fixture=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));
let savedBlob,savedFilename;
class Element{
 constructor(tag='div'){this.tag=tag;this.children=[];this.attrs={};this.style={};this.dataset={};this.clientWidth=760;this.scrollHeight=0;this.scrollWidth=0;this.scrollTop=0;this.scrollLeft=0;this.listeners={};this.textContent='';this.value='';this.hidden=false;this.checked=false;this.disabled=false;this.className='';this.open=false;this.classList={remove:(x)=>{this.className=this.className.split(' ').filter(a=>a!==x).join(' ')},toggle:(x,on)=>{this.classList.remove(x);if(on)this.className+=' '+x}};}
 click(){this.clicked=true;if(this.tag==='a')savedFilename=this.download;}
 append(...items){this.children.push(...items);}
 replaceChildren(...items){this.children=[...items];}
 setAttribute(k,v){this.attrs[k]=String(v);}
 addEventListener(k,f){this.listeners[k]=f;}
 get lastElementChild(){return this.children.at(-1);}
}
const ids={};for(const m of html.matchAll(/\bid="([^"]+)"/g))ids[m[1]]=new Element();
ids.condition.value='full';ids.observationModel.value='pen_nep';
const document={getElementById(id){assert(ids[id],'Missing DOM id '+id);return ids[id];},createElement(tag){return new Element(tag);},createElementNS(ns,tag){return new Element(tag);},createTextNode(text){return String(text);},querySelectorAll(sel){assert.strictEqual(sel,'#chatPanel button');return [ids.start,ids.send,ids.abort,ids.restart,ids.useOption];}};
const queue=fixture.steps.slice();let fetchError;
const fetch=async (path,options={})=>{
 try{
  const exp=queue.shift();assert(exp,'Unexpected fetch: '+path);
  assert.strictEqual(path,exp.path);assert.strictEqual(options.method||'GET',exp.method);
  assert.deepStrictEqual(options.body?JSON.parse(options.body):null,exp.body);
  return {ok:true,json:async()=>exp.result};
 }catch(e){fetchError=e;throw e;}
};
const ctx=vm.createContext({document,window:{addEventListener(){}},console,fetch,Blob,URL:{createObjectURL(blob){savedBlob=blob;return 'blob:test';},revokeObjectURL(){}},requestAnimationFrame:f=>f(),setTimeout:()=>0,location:{search:''}});
require('./page_scripts.cjs')(html, ctx);
const idle=()=>new Promise(r=>setImmediate(r));
function descendants(e){return [e,...e.children.flatMap(n=>typeof n==='object'?descendants(n):[])];}
function texts(e){return descendants(e).map(x=>x.textContent).join('\n');}
function stateCheck(trace,i){
 const state=i?trace.turns[i-1]:trace.initial;
 const nodes=descendants(ids.graph).filter(e=>e.attrs['data-argument']);
 const edges=descendants(ids.graph).filter(e=>e.attrs['data-relation']);
 assert.deepStrictEqual(nodes.map(n=>n.attrs['data-argument']).sort(),state.active.slice().sort());
 assert.deepStrictEqual(edges.map(e=>[e.attrs['data-relation'],e.attrs['data-source'],e.attrs['data-target']].join('|')).sort(),
 [...state.supports.map(e=>['support',...e].join('|')),...state.attacks.map(e=>['attack',...e].join('|'))].sort());
 const labelNodes=descendants(ids.graph).filter(e=>e.attrs['data-edge-label']);
 assert.strictEqual(labelNodes.length,edges.filter(e=>e.attrs['data-dependency']!=='—').length);
 for(const e of edges){const dep=e.attrs['data-dependency'];if(dep!=='—')assert(labelNodes.some(n=>n.attrs['data-edge-label']===dep&&n.attrs['data-source']===e.attrs['data-source']&&n.attrs['data-target']===e.attrs['data-target']&&n.textContent===dep));}
 for(const e of edges){const p=e.children.find(x=>x.tag==='path');assert.strictEqual(p.attrs.stroke,e.attrs['data-relation']==='attack'?'#b6434b':'#21805e');assert(!p.attrs['stroke-dasharray']);}
 for(const n of nodes){let id=n.attrs['data-argument'];assert(texts(n).includes('σ = '+state.strengths[id]));assert(texts(n).includes('τ = '+state.base[id]));}
 assert.strictEqual(ids.timeline.children.length,trace.turns.length+1);
 assert.strictEqual(ids.timeline.children[i].attrs['aria-current'],'step');
}
async function click(x){assert(!x.disabled,'Attempted disabled control');await x.onclick();await idle();if(fetchError)throw fetchError;}
async function choose(index){
 assert(ids.options.children.some(o=>o.value===String(index)));
 const queued=queue.length;
 ids.options.value=String(index);ids.options.onchange();await idle();
 assert.strictEqual(queue.length,queued,'Selecting a dropdown option must not commit');
 assert(!ids.useOption.disabled);
 await click(ids.useOption);
}

(async()=>{
 await idle();
 // Optional historical all-dependency trace: test every move and all labels
 // without altering the raw archive or requiring a network replay request.
 if(process.argv[4]){
  const old=JSON.parse(fs.readFileSync(process.argv[4],'utf8'));
  await ids.traceFile.onchange({target:{files:[{name:'historical.json',text:async()=>JSON.stringify(old)}],value:'x'}});
  const labels=new Set();
  for(let i=0;i<=old.turns.length;i++){
   ids.timeline.children[i].onclick();stateCheck(old,i);
   descendants(ids.graph).filter(e=>e.attrs['data-edge-label']).forEach(e=>labels.add(e.attrs['data-edge-label']));
  }
  assert.deepStrictEqual([...labels].sort(),['PEN','PU','DK','NEP','NU','KU','RN','UN'].sort());
  ids.download.onclick();assert.deepStrictEqual(JSON.parse(await savedBlob.text()),old);
  await click(ids.returnLive);
  console.log('PASS: all eight renamed labels across historical graph states; original JSON preserved');
 }
 assert(!ids.scenarioSetting.hidden && !ids.start.disabled);
 assert(ids.scenario.children.some(x=>x.value==='synthetic_machine@1'));assert(ids.scenario.children.some(x=>x.value==='iris_classification@2'));
 assert.strictEqual(ids.scenario.value,'synthetic_machine@1');
 assert.strictEqual(ids.caseTitle.textContent,'Machine-inspection prediction');
 assert.strictEqual(ids.dialogueMode.value,'natural');ids.dialogueMode.value='controlled';ids.dialogueMode.onchange();assert(!ids.apiSetting.hidden);
 await click(ids.start);
 stateCheck(fixture.traces.synthetic_initial,0);
 assert(ids.caseDescription.textContent.includes('100%'));
 assert(ids.setup.hidden && ids.dialogue.hidden===false);
 assert(ids.useOption.disabled);assert.strictEqual(ids.options.value,'');
 await choose(queue[0].body.index);
 const s=fixture.traces.synthetic_open;
 stateCheck(s,s.turns.length);
 assert(texts(ids.messages).includes('Temperature and vibration'));
 const beforeChat=texts(ids.messages), beforeCase=ids.caseDescription.textContent;
 await ids.traceFile.onchange({target:{files:[{name:'Iris archive.json',text:async()=>JSON.stringify(fixture.iris_archive)}],value:'x'}});
 assert(!ids.archiveCase.hidden);
 assert(ids.archiveCase.textContent.includes('Iris species classification')&&ids.archiveCase.textContent.includes('97.4%'));
 assert.strictEqual(ids.caseDescription.textContent,beforeCase);
 assert.strictEqual(texts(ids.messages),beforeChat);
 await click(ids.verifyTrace);
 assert(ids.verificationStatus.textContent.startsWith('Verified:'));
 assert(JSON.parse(ids.verificationJson.textContent).scenario_id==='iris_classification');
 ids.download.onclick();assert(savedFilename.startsWith('dialogue-iris_classification-v1-'));
 assert.deepStrictEqual(JSON.parse(await savedBlob.text()),fixture.iris_archive);
 await click(ids.returnLive);assert(ids.archiveCase.hidden);
 stateCheck(s,s.turns.length);
 assert.strictEqual(texts(ids.messages),beforeChat);
 await click(ids.restart);
 assert(ids.timeline.hidden&&!ids.setup.hidden&&ids.dialogue.hidden);
 ids.scenario.value='iris_classification@2';ids.scenario.onchange();
 assert.strictEqual(ids.caseTitle.textContent,'Iris species classification');
 assert(ids.caseDescription.textContent.includes('measured flowers'));
 ids.llm.checked=true;ids.llm.onchange();ids.llmObs.checked=true;
 await click(ids.start);stateCheck(fixture.traces.iris_initial,0);
 assert(ids.caseDescription.textContent.includes('petal length: 4.4 cm'));
 assert(ids.caseDescription.textContent.includes('97.4%'));
 assert(!ids.textEntry.hidden);
 ids.review.checked=true;ids.raw.value='Why did it predict versicolor?';await click(ids.send);
 assert(ids.proposal.textContent.startsWith('Suggested interpretation'));
 stateCheck(fixture.traces.iris_proposal,0);
 assert(ids.options.className.includes('suggested'));assert.strictEqual(ids.useOption.textContent,'Confirm');
 assert.strictEqual(ids.options.value,String(queue[0].body.index));
 const suggestedValue=ids.options.value,alternative=ids.options.children.find(o=>o.value!==''&&o.value!==suggestedValue);
 const waiting=queue.length;
 if(alternative){ids.options.value=alternative.value;ids.options.onchange();assert.strictEqual(ids.useOption.textContent,'Choose');assert(!ids.options.className.includes('suggested'));}
 ids.options.value=suggestedValue;ids.options.onchange();assert.strictEqual(ids.useOption.textContent,'Confirm');
 assert.strictEqual(queue.length,waiting,'Changing the proposed dropdown selection must not commit');
 await click(ids.useOption);
 let iris=fixture.traces.iris_open;stateCheck(iris,iris.turns.length);
 assert(texts(ids.messages).includes('versicolor')&&texts(ids.messages).includes('petal length'));
 assert(texts(ids.messages).includes('Does it make sense'));
 assert(ids.options.children.some(o=>o.textContent==='Yes')&&ids.options.children.some(o=>o.textContent==='No'));
 ids.timeline.children[0].onclick();assert(!ids.latest.hidden);
 const firstMessage=ids.messages.children[0];
 ids.raw.value='Yes, that makes sense.';await click(ids.send);
 stateCheck(fixture.traces.iris_answer_preview,0);
 assert(!ids.latest.hidden,'An uncommitted interpretation changed the selected historical state');
 assert.strictEqual(ids.useOption.textContent,'Confirm');
 assert.strictEqual(ids.options.children.find(o=>o.value===ids.options.value).textContent,'Yes');
 ids.messages.scrollHeight=1250;ids.messages.scrollTop=0;
 ids.review.checked=false;ids.review.listeners.change();assert.strictEqual(ids.options.value,'');assert(ids.useOption.disabled);
 ids.raw.value='Yes, that makes sense.';await click(ids.send);
 assert.strictEqual(ids.messages.scrollTop,1250);
 assert.strictEqual(ids.messages.children[0],firstMessage,'Chat history was replaced rather than appended');
 assert(ids.latest.hidden,'Live view did not resume after new moves');
 iris=fixture.traces.iris_answer;stateCheck(iris,iris.turns.length);
 assert(texts(ids.messages).includes('positive evidence'));
 await choose(queue[0].body.index);
 iris=fixture.traces.iris_counterfactual;stateCheck(iris,iris.turns.length);
 await choose(queue[0].body.index);
 const final=fixture.traces.iris_final;assert(ids.status.textContent==='Goal satisfied');
 for(let i=0;i<=final.turns.length;i++){ids.timeline.children[i].onclick();stateCheck(final,i);}
 ids.latest.onclick();
 await click(ids.verifyTrace);assert(ids.verificationStatus.textContent.startsWith('Verified:'));
 ids.download.onclick();assert(savedFilename.startsWith('dialogue-iris_classification-v2-'));
 assert.deepStrictEqual(JSON.parse(await savedBlob.text()),final);
 const irisChat=texts(ids.messages),irisCase=ids.caseDescription.textContent;
 await ids.traceFile.onchange({target:{files:[{name:'old.json',text:async()=>JSON.stringify(fixture.legacy_synthetic)}],value:'x'}});
 assert(ids.archiveCase.textContent.includes('Machine-inspection prediction'));
 assert.strictEqual(ids.caseDescription.textContent,irisCase);
 assert.strictEqual(texts(ids.messages),irisChat);
 await click(ids.verifyTrace);assert(JSON.parse(ids.verificationJson.textContent).scenario_view==='not_recorded_legacy');
 await click(ids.returnLive);assert(ids.archiveCase.hidden);stateCheck(final,final.turns.length);
 assert.strictEqual(texts(ids.messages),irisChat);
 assert.strictEqual(queue.length,0);
 console.log('PASS: compact dropdown selection without premature commitment, suggested response confirmation, direct replies, review clearing, auto-scroll and latest state, scenario selection, exact historical EUM rendering, archive isolation, save/load, verification and return to live.');
})().catch(e=>{console.error(e);process.exitCode=1;});
