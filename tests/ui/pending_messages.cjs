// Simulated DOM / delayed HTTP checks; node tests/ui/pending_messages.cjs
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('adaptive_explanations/web/static/workspace.html','utf8');
class Element {
 constructor(){Object.assign(this,{children:[],textContent:'',value:'',checked:false,hidden:false,disabled:false,style:{},listeners:{},classList:{toggle(){}},scrollHeight:200,scrollTop:0});}
 append(...items){this.children.push(...items);}
 replaceChildren(...items){this.children=items;}
 addEventListener(k,f){this.listeners[k]=f;}
}
const ids=Object.fromEntries([...html.matchAll(/\bid="([^"]+)"/g)].map(m=>[m[1],new Element()]));
const document={getElementById:id=>ids[id],createElement:()=>new Element(),querySelectorAll:()=>[ids.start,ids.send,ids.useOption,ids.abort,ids.restart]};
let waiting=[];
const config={openai_available:true,natural_conversation_available:true,interactive_metadata_available:true,scenarios:[{id:'iris',version:2,label:'Iris',preview:'case'}],default_scenario:{id:'iris',version:2}};
function response(data){return {ok:true,json:async()=>data};}
const fetch=(path,options={})=>path==='/config'?Promise.resolve(response(config)):new Promise(resolve=>waiting.push({path,body:JSON.parse(options.body),resolve}));
const ctx=vm.createContext({document,fetch,console,inspector:{sync(){},clear(){}},requestAnimationFrame:f=>f()});
require('./page_scripts.cjs')(html, ctx, {chatOnly: true});
const idle=()=>new Promise(r=>setImmediate(r));
const rows=()=>ids.messages.children.map(r=>r.children.at(-1).children.slice(0,2).map(x=>x.textContent));
const option={index:0,kind:'open',topic:'model_overview',label:'Open topic: Model overview'};
const state=(revision,messages)=>({session_id:'s',revision,status:'running',formal_moves:revision,budget:24,observation_model:'pen_nep',openai:true,natural_conversation:true,messages,options:[option],scenario_view:{label:'Iris',description:'case'}});
function finish(path,data){const req=waiting.shift();assert.strictEqual(req.path,path);req.resolve(response(data));return req.body;}
(async()=>{
 await idle();assert.strictEqual(ids.dialogueMode.value,'natural');assert(ids.apiSetting.hidden);
 let task=ids.start.onclick();
 assert.strictEqual(finish('/sessions',state(0,[])).interactive_metadata,true);await task;
 ids.raw.value='What is this model about?';task=ids.send.onclick();
 assert.deepStrictEqual(rows(),[['You · Sending…','What is this model about?']]);
 assert.strictEqual(ids.messages.scrollTop,ids.messages.scrollHeight);
 const bg=[{agent:'ua',source:'model_metadata',formal:false,text:ids.raw.value},{agent:'interface',source:'model_metadata',formal:false,text:'Iris classification.'}];
 finish('/sessions/s/message',{accepted:false,routing_exchange:true,state:state(0,bg)});await task;
 assert.deepStrictEqual(rows(),[['You','What is this model about?'],['Explainer · Model context','Iris classification.']]);
 ids.review.checked=true;ids.raw.value='Explain the model overview';task=ids.send.onclick();
 assert.deepStrictEqual(rows().at(-1),['You · Interpreting…','Explain the model overview']);
 finish('/sessions/s/interpret',{index:0});await task;
 assert.deepStrictEqual(rows().at(-1),['You · Awaiting confirmation','Explain the model overview']);
 task=ids.useOption.onclick();assert.deepStrictEqual(rows().at(-1),['You · Sending…','Explain the model overview']);
 const formal=[...bg,{agent:'ua',text:'Explain the model overview'},{agent:'xa',kind:'present',text:'The model predicts Iris species.'}];
 assert.strictEqual(finish('/sessions/s/turn',state(4,formal)).confirm,true);await task;
 assert.strictEqual(rows().length,4);assert.deepStrictEqual(rows()[2],['You','Explain the model overview']);
 ids.options.value='0';ids.options.onchange();task=ids.useOption.onclick();
 assert.deepStrictEqual(rows().at(-1),['You · Sending…',option.label]);
 finish('/sessions/s/turn',state(5,[...formal,{agent:'ua',text:option.label}]));await task;
 assert.strictEqual(rows().length,5);assert.deepStrictEqual(rows().at(-1),['You',option.label]);
 assert.strictEqual(waiting.length,0);console.log('PASS: immediate user bubble, metadata exchange, review and controlled choice, no duplicate posts.');
})().catch(e=>{console.error(e);process.exitCode=1;});
