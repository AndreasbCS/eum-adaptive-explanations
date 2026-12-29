// Test the actual setup controller and Start handlers in both entry points.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const root='adaptive_explanations/web/static/';
const conditions=['full','eum','quality','fixed','manuscript'];
const profiles=['pen_nep','minimal','pen','nep'];
class Element {
 constructor(){Object.assign(this,{children:[],textContent:'',value:'',checked:false,hidden:false,disabled:false,style:{},listeners:{},classList:{toggle(){},remove(){}},dataset:{},scrollHeight:200,scrollTop:0});}
 append(...items){this.children.push(...items);}
 replaceChildren(...items){this.children=items;}
 addEventListener(k,f){this.listeners[k]=f;}
}
const idle=()=>new Promise(r=>setImmediate(r));
const available={openai_available:true,natural_conversation_available:true,interactive_metadata_available:true,
 scenarios:[{id:'iris',version:2,label:'Iris',preview:'case'},{id:'synthetic',version:1,label:'Machine',preview:'machine'}],
 default_scenario:{id:'iris',version:2}};
function createPage(name,config){
 const html=fs.readFileSync(root+name+'.html','utf8');
 assert(/<details id="advancedSettings"[^>]*>/.test(html));
 assert(!/<details id="advancedSettings"[^>]*\bopen\b/.test(html));
 assert(html.indexOf('src="/session-setup.js"')>=0);
 const ids=Object.fromEntries([...html.matchAll(/\bid="([^"]+)"/g)].map(m=>[m[1],new Element()]));
 const document={getElementById:id=>ids[id],createElement:()=>new Element(),
 querySelectorAll:()=>[ids.start,ids.send,ids.useOption,ids.abort,ids.restart].filter(Boolean)};
 let posts=[];
 const response=data=>({ok:true,json:async()=>data});
 const fetch=async(path,opts={})=>{
   if(path==='/config')return response(config);
   const body=JSON.parse(opts.body);posts.push({path,body});
   return response({session_id:'s',revision:0,status:'running',formal_moves:0,budget:24,
   observation_model:body.observation_model,openai:body.use_openai,natural_conversation:body.natural_conversation,
   messages:[],options:[],scenario_view:{label:'Iris',description:'case'}});
 };
 const ctx=vm.createContext({document,fetch,console,inspector:{sync(){},clear(){}},requestAnimationFrame:f=>f()});
require('./page_scripts.cjs')(html, ctx, {chatOnly: true});
 const payload=()=>JSON.parse(vm.runInContext('JSON.stringify(dialogueSetup.payload())',ctx));
 return {ids,posts,payload};
}
async function testPage(name){
 const {ids,posts,payload}=createPage(name,available);
 await idle();
 assert.equal(posts.length,0);assert.equal(ids.dialogueMode.value,'natural');
 assert.equal(ids.condition.value,'full');assert.equal(ids.observationModel.value,'pen_nep');
 assert(ids.apiSetting.hidden);assert(!ids.apiDisclosure.hidden);
 for(const mode of ['controlled','natural']){
  ids.dialogueMode.value=mode;ids.dialogueMode.onchange();
  for(const condition of conditions)for(const profile of profiles){
   ids.condition.value=condition;ids.observationModel.value=profile;
   ids.scenario.value='synthetic@1';ids.scenario.onchange();
   assert.deepStrictEqual(payload(),{condition,observation_model:profile,use_openai:mode==='natural',
    llm_observations:false,natural_conversation:mode==='natural',natural_policy_version:14,controlled_policy_version:6,
    scenario_id:'synthetic',scenario_version:1,interactive_metadata:true});
  }
 }
 ids.dialogueMode.value='controlled';ids.dialogueMode.onchange();
 assert(!ids.apiSetting.hidden);assert(ids.apiDisclosure.hidden);assert(ids.llmObs.disabled);
 ids.llm.checked=true;ids.llm.onchange();assert(!ids.llmObs.disabled);
 assert(payload().use_openai&&!payload().llm_observations);
 ids.llmObs.checked=true;assert(payload().llm_observations);
 ids.dialogueMode.value='natural';ids.dialogueMode.onchange();
 assert(ids.apiSetting.hidden&&ids.llmObs.disabled);
 assert(payload().use_openai&&!payload().llm_observations);
 ids.dialogueMode.value='controlled';ids.dialogueMode.onchange();
 assert(payload().llm_observations);
 ids.llm.checked=false;ids.llm.onchange();
 assert(ids.llmObs.disabled&&!ids.llmObs.checked&&!payload().use_openai);
 assert.equal(posts.length,0);
 ids.condition.value='quality';ids.observationModel.value='nep';
 const expected=payload();await ids.start.onclick();
 assert.deepStrictEqual(posts,[{path:'/sessions',body:expected}]);
 const noAPI=createPage(name,{...available,openai_available:false});
 await idle();assert.equal(noAPI.ids.dialogueMode.value,'controlled');
 assert(noAPI.ids.naturalModeOption.disabled&&noAPI.ids.apiSetting.hidden&&!noAPI.ids.apiUnavailable.hidden);
 assert(!noAPI.payload().use_openai&&!noAPI.payload().natural_conversation);
 noAPI.ids.dialogueMode.value='natural';assert.throws(noAPI.payload,/unavailable/);
 const legacy=createPage(name,{...available,scenarios:[],default_scenario:null,natural_conversation_available:false,interactive_metadata_available:false});
 await idle();assert.equal(legacy.ids.dialogueMode.value,'controlled');assert(legacy.ids.scenarioSetting.hidden);
 assert(!('scenario_id' in legacy.payload())&&!('interactive_metadata' in legacy.payload()));
 assert(!legacy.ids.apiSetting.hidden);
 console.log('PASS:',name,'40 setting combinations, toggle isolation, defaults, unavailable API, actual Start request.');
}
(async()=>{
 await testPage('index');await testPage('workspace');
 const html=fs.readFileSync(root+'inspector.html','utf8');
 assert(/<details id="sessionSettings"[^>]*>/.test(html));
 assert(!/<details id="sessionSettings"[^>]*\bopen\b/.test(html));
 assert(html.includes('href="/"'));
 const rows=[];const ids={settingsDetail:new Element(),sessionSettings:new Element()};
 const ctx=vm.createContext({$:id=>ids[id],kv:(view,values)=>rows.push(...JSON.parse(JSON.stringify(values)))});
 const functionSource=html.slice(html.indexOf('function renderSessionSettings('),html.indexOf('function load(r,source)'));
 vm.runInContext(functionSource,ctx);
 vm.runInContext('renderSessionSettings({condition:"fixed",observation_model:"nep",interface_policy:"natural_conversation_v10",semantics:"dfquad",replay_manifest:{observation_extraction:"recorded_natural"}})',ctx);
 assert.equal(rows[0][1],'Natural conversation');assert(rows[1][1].includes('Fixed'));assert(rows[2][1].includes('NEP'));
 assert.equal(rows[3][1],'Enabled');assert(!ids.sessionSettings.hidden);
 console.log('PASS: inspector read-only configuration display.');
})().catch(e=>{console.error(e);process.exitCode=1;});
