/* Timeline, EUM and move details shared by the standalone inspector and workspace.
The host controls live polling, file selection and which prefix to display. */
'use strict';

function isNaturalPolicy(name) {
  return typeof name === 'string' && /^natural_conversation_v(?:[1-9]|1[0-4])$/.test(name);
}

function createTraceView({workspace, topicName, select, getRecord}) {
  const $ = id => document.getElementById(id);
  const minScale = workspace ? 0.82 : 0.7;
  const margin = workspace ? 20 : 24;
  let zoom = 1, graphSize = [1,1], nodeSelected = null;
  const palette={know:['Knowledge','#e8f1fb','#286ca1','K'],und:['Understanding','#e4f6f0','#16735e','U'],need:['Need','#fff1d9','#aa741c','N'],request:['Request','#f1eafb','#8053a9','R'],positive:['Positive','#e5f6e8','#247d49','P'],negative:['Negative','#feecee','#b6434b','N'],demonstrate:['Demonstrate','#e4f5f8','#217d90','D'],other:['Other','#edf0f3','#5a6975','?']};
  const el=(tag,cls,txt)=> {
    const a=document.createElement(tag);
    if(cls)a.className=cls;
    if(txt!==undefined)a.textContent=txt;
    return a;
  };
  const svg=(tag,attrs={},txt)=> {
    const a=document.createElementNS('http://www.w3.org/2000/svg',tag);
    for(const [k,v] of Object.entries(attrs))a.setAttribute(k,v);
    if(txt!==undefined)a.textContent=txt;
    return a;
  };

  function num(v) {
    if(v===undefined||v===null)return NaN;
    const p=String(v).split('/');
    return Number(p[0])/(p.length===2?Number(p[1]):1);
  }
  const fmt=v=>Number.isFinite(num(v))?num(v).toFixed(4):'—';
  function showValue(v) {
    return v===null||v===undefined?'—':Array.isArray(v)?(v.length?v.join('\n'):'∅'):String(v);
  }
  function kv(parent,rows) {
    const d=el('dl','kv');
    for(const [k,v] of rows) {
      d.append(el('dt','',k),el('dd','',showValue(v)));
    }parent.append(d);
  }
  function block(parent,title,content) {
    const d=el('div','block');
    d.append(el('h3','',title));
    if(typeof content==='string')d.append(el('p','',content));
    else d.append(content);
    parent.append(d);
  }
  function list(values) {
    if(!values?.length)return el('p','muted','∅');
    const u=el('ul','mono');
    for(const x of values)u.append(el('li','',x));
    return u;
  }
  function jsonDetails(parent,title,value) {
    const d=el('details');
    d.append(el('summary','',title),el('pre','',JSON.stringify(value,null,2)));
    parent.append(d);
  }
  function userRecords(r) {
    return (r.grounding_records||[]).filter(x=>x.chosen);
  }
  function userAt(t) {
    return userRecords(getRecord()).find(x=>x.revision===t-1);
  }
  function getState(i) {
    return i?getRecord().turns[i-1]:getRecord().initial;
  }
  function labelMove(m) {
    if(!m)return 'Initial state';
    return m.utterance|| (m.kind==='compute'?'Compute '+m.operation: m.kind+' '+topicName(m.topic));
  }
  function renderTimeline(selected, follow) {
    const oldTop=$('timeline').scrollTop;
    $('timeline').replaceChildren();
    for(let i=0;i<=getRecord().turns.length;i++) {
      const m=i?getState(i).move:null;
      const b=el('button','step'+(i===selected?' selected':''));
      b.type='button';
      b.setAttribute('aria-current',i===selected?'step':'false');
      b.dataset.step=i;
      const body=el('div');
      body.append(el('strong',m?'tag '+m.agent:'tag',m?m.agent+' · '+m.kind:'Initial state'));
      if(m?.topic)body.append(el('div','muted',topicName(m.topic)));
      body.append(el('div','preview',m?(userAt(i)?.raw??labelMove(m)):'D₀ = ∅ · M₀ · K₀ = ∅'));
      b.append(el('span','num',String(i).padStart(2,'0')),body);
      b.onclick=()=>select(i,false);
      $('timeline').append(b);
    }$('timeline').scrollTop=oldTop;
    $('moveCount').textContent=getRecord().turns.length+' moves';
    if(follow) {
      $('timeline').scrollTop=$('timeline').scrollHeight;
      $('timeline').scrollLeft=$('timeline').scrollWidth;
    }
  }
  function observationKind(kind) {
    return kind==='correct'?'positive':kind==='incorrect'?'negative':kind;
  }
  function graphMeta() {
    const g=getRecord().global,meta=Object.create(null);
    for(const type of ['know','und','need'])for(const [topic,id] of Object.entries(g[type]||{}))meta[id]={type,topic};
    for(const o of g.obs)meta[o.argument]={type:observationKind(o.kind),topic:o.topic,time:o.time};
    return meta;
  }
  function dependency(a,b,meta,type) {
    const x=meta[a],y=meta[b];
    if(!x||!y||x.topic!==y.topic)return '—';
    const dep=({'know:und':'KU','und:need':'UN','request:need':'RN','positive:und':'PU','negative:und':'NU','demonstrate:know':'DK','positive:negative':'PEN','negative:positive':'NEP'})[x.type+':'+y.type];
    if(!dep)return '—';
    if(['PEN','NEP'].includes(dep)&&!(x.time>y.time))return '—';
    const actualAttack=['UN','NU','PEN','NEP'].includes(dep);
    return actualAttack===(type.toLowerCase()==='attack')?dep:'—';
  }

  function scale(floor) {
    return Math.min(1, Math.max(floor, ($('graphWrap').clientWidth - margin) / graphSize[0]));
  }
  function sizeGraph() {
    const ratio = scale(minScale) * zoom;
    $('graph').setAttribute('width', graphSize[0] * ratio);
    $('graph').setAttribute('height', graphSize[1] * ratio);
  }

  $('plus').onclick = () => {
    if (workspace && !getRecord()) return;
    zoom = Math.min(3, zoom * 1.25);
    sizeGraph();
  };
  $('minus').onclick = () => {
    if (workspace && !getRecord()) return;
    zoom = Math.max(.65, zoom / 1.25);
    sizeGraph();
  };
  $('fit').onclick = () => {
    if (workspace && !getRecord()) return;
    zoom = scale(.05) / scale(minScale);
    sizeGraph();
  };
  window.addEventListener('resize', () => {
    if (getRecord()) sizeGraph();
  });

  function renderGraph(s,prev,meta) {
    const root=$('graph');
    root.replaceChildren();
    const active=new Set(s.active);
    const prevSet=new Set(prev?.active||[]);
    let groups=Object.create(null);
    for(const c of getRecord().global.topics||[])groups[c]=[];
    for(const id of s.active) {
      const c=meta[id]?.topic||'Other arguments';
      (groups[c]??=[]).push(id);
    }
    const nodeW=145,nodeH=65,space=27,obsGap=14;
    const final=getState(getRecord().turns.length);
    let maxObs=Math.max(3,...Object.keys(groups).map(c=>final.active.filter(id=>meta[id]?.topic===c&&meta[id]?.time!==undefined).length));
    const w=Math.max(650, maxObs*(nodeW+space)+72);
    const pos=Object.create(null);
    let y=12;
    const defs=svg('defs');
    for(const [id,color] of [['support','#21805e'],['attack','#b6434b']]) {
      const m=svg('marker',{id,viewBox:'0 0 10 10',refX:9,refY:5,markerWidth:7,markerHeight:7,orient:'auto-start-reverse'});
      m.append(svg('path',{d:'M0 0 L10 5 L0 10 z',fill:color}));
      defs.append(m);
    }root.append(defs);
    const trackByEdge=Object.create(null);
    for(const [topic,ids] of Object.entries(groups)) {
      if(!ids.length)continue;
      const obs=ids.filter(id=>meta[id]?.time!==undefined).sort((a,b)=>meta[a].time-meta[b].time||a.localeCompare(b));
      const prop=ids.filter(id=>!obs.includes(id)).sort((a,b)=>['know','und','need'].indexOf(meta[a]?.type)-['know','und','need'].indexOf(meta[b]?.type)||a.localeCompare(b));
      // Stable layout for all selected states in this trace: reserve the extent
      // needed by its final active observations and later-to-earlier attack arcs.
      const finalObs=final.active.filter(id=>meta[id]?.topic===topic&&meta[id]?.time!==undefined).sort((a,b)=>meta[a].time-meta[b].time||a.localeCompare(b));
      const ranks=new Map(finalObs.map((id,i)=>[id,i]));
      const observationArcs=final.attacks.filter(([a,b])=>ranks.has(a)&&ranks.has(b)&&['PEN','NEP'].includes(dependency(a,b,meta,'attack')))
      .map(([a,b])=>({a,b,lo:Math.min(ranks.get(a),ranks.get(b)),hi:Math.max(ranks.get(a),ranks.get(b))}))
      .sort((a,b)=>(a.hi-a.lo)-(b.hi-b.lo)||a.lo-b.lo||a.a.localeCompare(b.a)||a.b.localeCompare(b.b));
      const tracks=[];
      for(const arc of observationArcs) {
        let track=tracks.findIndex(row=>row.every(other=>arc.hi<other.lo||arc.lo>other.hi));
        if(track<0) {
          track=tracks.length;
          tracks.push([]);
        }
        tracks[track].push(arc);
        trackByEdge[arc.a+'|'+arc.b]=track;
      }
      const laneH=finalObs.length?288+tracks.length*24:128;
      const obsY=y+70+tracks.length*24;
      root.append(svg('rect',{x:4,y,width:w-8,height:laneH,rx:11,fill:'#fff',stroke:'#dbe5e8'}),svg('text',{x:19,y:y+23,fill:'#405967','font-size':14,'font-weight':650},topicName(topic)));
      const pp=(w-60-prop.length*nodeW)/Math.max(1,prop.length-1);
      prop.forEach((id,j)=>pos[id]={x:30+j*(nodeW+pp),y:y+laneH-nodeH-16});
      obs.forEach((id,j)=>pos[id]={x:30+j*(nodeW+space),y:obsY});
      y+=laneH+12;
    }
    graphSize=[w,Math.max(y,150)];
    root.setAttribute('font-family','system-ui, Segoe UI, sans-serif');
    root.setAttribute('viewBox',`0 0 ${w} ${graphSize[1]}`);
    const edges=[...s.supports.map(e=>[...e,'support']),...s.attacks.map(e=>[...e,'attack'])];
    const prevEdges=new Set([...(prev?.supports||[]).map(e=>'support'+e.join('|')),...(prev?.attacks||[]).map(e=>'attack'+e.join('|'))]);
    const edgeLayer=svg('g'),labelLayer=svg('g');
    root.append(edgeLayer,labelLayer);
    const occupiedLabels=[];
    function addRelationLabel(dep,a,b,color,candidates) {
      if(dep==='—')return;
      const pos=candidates.find(([x,y])=>occupiedLabels.every(([ox,oy])=>Math.abs(x-ox)>=31||Math.abs(y-oy)>=15))||candidates[0];
      occupiedLabels.push(pos);
      labelLayer.append(svg('text',{x:pos[0],y:pos[1],fill:color,'text-anchor':'middle','font-size':11,'font-weight':700,stroke:'white','stroke-width':4,'paint-order':'stroke','data-edge-label':dep,'data-source':a,'data-target':b},dep));
    }
    function bezier(p0,p1,p2,p3,t) {
      const u=1-t;
      return u*u*u*p0+3*u*u*t*p1+3*u*t*t*p2+t*t*t*p3;
    }
    for(const [a,b,type] of edges) {
      const A=pos[a],B=pos[b];
      if(!A||!B)continue;
      const dep=dependency(a,b,meta,type),observationArc=dep==='PEN'||dep==='NEP';
      let path,tx,ty,labelCandidates;
      const ac=A.x+nodeW/2;
      const incoming=edges.filter(([src,dst,k])=>dst===b&&pos[src]&&(observationArc?(dependency(src,dst,meta,k)==='PEN'||dependency(src,dst,meta,k)==='NEP'):(pos[src].y!==B.y))).sort((e,f)=>pos[e[0]].x-pos[f[0]].x||e[0].localeCompare(f[0]));
      const port=incoming.findIndex(e=>e[0]===a&&e[2]===type);
      const bc=port<0?B.x+nodeW/2:B.x+14+(port+1)*(nodeW-28)/(incoming.length+1);
      const fresh=!prevEdges.has(type+[a,b].join('|'));
      const color=type==='attack'?'#b6434b':'#21805e';
      if(observationArc&&A.y===B.y) {
        const track=trackByEdge[a+'|'+b]??0,top=A.y-28-track*24;
        path=`M ${ac} ${A.y} C ${ac} ${top} ${bc} ${top} ${bc} ${B.y-2}`;
        tx=(ac+bc)/2;
        ty=A.y+.75*(top-A.y)-5;
      }
      else if(A.y===B.y) {
        const right=B.x>A.x;
        const start=right?A.x+nodeW:A.x,end=right?B.x-2:B.x+nodeW+2;
        path=`M ${start} ${A.y+nodeH/2} L ${end} ${B.y+nodeH/2}`;
        tx=(start+end)/2;
        ty=A.y+nodeH/2-7;
      }
      else {
        const down=B.y>A.y,ay=down?A.y+nodeH:A.y,by=down?B.y-2:B.y+nodeH+2;
        const mid=(ay+by)/2;
        path=`M ${ac} ${ay} C ${ac} ${mid} ${bc} ${mid} ${bc} ${by}`;
        labelCandidates=[.28,.4,.52,.65,.76].map(t=>[bezier(ac,ac,bc,bc,t),bezier(ay,mid,mid,by,t)-5]);
      }
      const g=svg('g',{'data-relation':type,'data-source':a,'data-target':b,'data-dependency':dep});
      g.append(svg('title',{},a+' '+type+' → '+b+' ('+dep+')'));
      g.append(svg('path',{d:path,fill:'none',stroke:color,'stroke-width':fresh&&prev?2.7:1.7,'marker-end':`url(#${type})`,opacity:.9}));
      edgeLayer.append(g);
      addRelationLabel(dep,a,b,color,labelCandidates||[[tx,ty]]);
    }
    for(const id of s.active) {
      const p=pos[id];
      if(!p)continue;
      const m=meta[id]||{type:'other'},arr=palette[m.type]||palette.other;
      const newly=prev&&!prevSet.has(id);
      const g=svg('g',{'data-argument':id,tabindex:0,role:'button','aria-label':id+' base '+s.base[id]+' strength '+s.strengths[id],style:'cursor:pointer'});
      g.append(svg('title',{},id+'\nτ = '+s.base[id]+'\nσ = '+s.strengths[id]));
      g.append(svg('rect',{x:p.x,y:p.y,width:nodeW,height:nodeH,rx:8,fill:arr[1],stroke:nodeSelected===id?'#102f40':arr[2],'stroke-width':newly||nodeSelected===id?2.6:1.2}));
      g.append(svg('text',{x:p.x+10,y:p.y+19,'font-size':12,'font-weight':700,fill:arr[2]},m.time===undefined?arr[3]+' · '+arr[0]:arr[0]+' · t='+m.time));
      g.append(svg('text',{x:p.x+10,y:p.y+39,'font-size':11,fill:'#304754'},'τ '+fmt(s.base[id])));
      g.append(svg('text',{x:p.x+10,y:p.y+55,'font-size':12,'font-weight':700,fill:'#203945'},'σ '+fmt(s.strengths[id])));
      if(newly)g.append(svg('circle',{cx:p.x+nodeW-10,cy:p.y+10,r:4,fill:'#dc9b20',stroke:'#fff'}));
      const click=()=> {
        nodeSelected=id;
        renderGraph(s,prev,meta);
        const rel=edges.filter(([a,b])=>a===id||b===id);
        $('nodeDetail').hidden=false;
        $('nodeDetail').textContent=id+' · τ='+s.base[id]+' · σ='+s.strengths[id]+' · '+rel.map(([a,b,k])=>a+' '+k+' → '+b).join('; ');
      };
      g.addEventListener('click',click);
      g.addEventListener('keydown',e=> {
        if(e.key==='Enter'||e.key===' ') {
          e.preventDefault();
          click();
        }
      });
      root.append(g);
    }
    sizeGraph();
    $('graphSummary').textContent=s.active.length+' active arguments · '+s.supports.length+' supports · '+s.attacks.length+' attacks'+(prev?' · '+s.active.filter(a=>!prevSet.has(a)).length+' newly active':'');
  }
  function renderDetails(s,prev,meta,selected) {
    const m=s.move,u=userAt(selected),d=$('moveDetail'),state=$('stateDetail');
    d.replaceChildren();
    state.replaceChildren();
    if(m) {
      kv(d,[['Time t',selected],['Agent',m.agent],['Move kind',m.kind],['Topic c',m.topic],['Utterance v',m.utterance],['Evidence S',m.evidence],['Operation',m.operation]]);
      if(u) {
        block(d,'Original user input',el('p','utterance',u.raw??'Selected a displayed option.'));
        kv(d,[['Input mode',u.input_mode]]);
      }
      jsonDetails(d,'Exact formal move JSON',m);
    }

    else kv(d,[['Time t',0],['Dialogue prefix','∅'],['Evidence K₀','∅']]);
    block(state,'New observations Oₜ',list((s.observations||[]).map(o=>observationKind(o.kind)+'('+o.topic+', '+o.time+')')));
    block(state,selected?'Newly activated arguments':'Initial active arguments',list(s.active.filter(a=>!prev?.active.includes(a))));
    block(state,'New evidence in Kₜ',list((s.evidence||[]).filter(a=>!prev?.evidence.includes(a))));
    block(state,'Current evidence Kₜ',list(s.evidence||[]));
    if (workspace) {
      if(isNaturalPolicy(getRecord().interface_policy)||['adaptive_controlled_v1','adaptive_controlled_v2'].includes(getRecord().interface_policy)||getRecord().replay_manifest?.interaction_profile==='model_metadata_v1') {
        const acquired=new Set(s.evidence||[]);
        const facts=(getRecord().replay_manifest?.operation_evidence?.executions||getRecord().replay_manifest?.operation_evidence?.operations||[]).flatMap(op=>
        (op.evidence||[]).filter(f=>acquired.has(f.literal)).map(f=>({operation:op.id,key:f.key,literal:f.literal,fact:f.fact})));
        jsonDetails(state,'Computed values for acquired evidence',facts);
        const batch=(getRecord().replay_manifest?.candidate_batches||[]).find(b=>b.prefix===selected-1);
        if(m?.agent==='xa'&&batch)jsonDetails(state,'Recorded response candidates',batch.candidates);
        const note=getRecord().replay_manifest?.selection_notes?.[String(selected-1)];
        if(m?.agent==='xa'&&note)jsonDetails(state,'Presentation selection diagnostics',note);
      }
    }
    if(m?.kind==='present')block(state,'Grounded claims',list(s.claims||[]));
    if(s.strategy_decision) {
      block(state,'Strategy π',el('p','','Eligible: '+s.strategy_decision.eligible_count+' · Maximal: '+s.strategy_decision.maximal_count+' · Selected maximal: '+s.strategy_decision.selected_maximal));
    }
    if (workspace) {
      for(const x of (getRecord().replay_manifest?.routing_exchanges||[]).filter(x=>x.revision===selected))block(state,x.disposition==='background'?'Model context (not a formal move)':'Topic routing (not a formal move)',x.raw+'\n'+x.reply);
    }
    for(const f of (getRecord().interface_feedback||[]).filter(f=>f.t===selected))block(state,'Interface feedback (not a formal move)',f.text);
    if(selected===getRecord().turns.length)jsonDetails(state,'Recorded outcome and verification',getRecord().outcome);
    $('args').replaceChildren();
    for(const id of s.active) {
      const tr=el('tr',prev&&!prev.active.includes(id)?'new':'');
      const v=num(s.strengths[id]),old=num(prev?.strengths[id]);
      const delta=Number.isFinite(old)?(v-old):null;
      for(const [index,txt] of [id,palette[meta[id]?.type]?.[0]||'Other',s.base[id]+' ('+fmt(s.base[id])+')',s.strengths[id]+' ('+fmt(s.strengths[id])+')',delta===null?'—':(delta>0?'+':'')+delta.toFixed(4)].entries())tr.append(el('td',index===0?'mono':index>=2?'score':'',txt));
      $('args').append(tr);
    }
    $('relations').replaceChildren();
    for(const [type,rels] of [['Support',s.supports],['Attack',s.attacks]])for(const [a,b] of rels) {
      const tr=el('tr');
      tr.append(el('td','mono',a),el('td',type==='Attack'?'':'',type+' →'),el('td','mono',b),el('td','',dependency(a,b,meta,type)));
      $('relations').append(tr);
    }if(!s.supports.length&&!s.attacks.length) {
      const tr=el('tr'),td=el('td','muted','No active relations');
      td.colSpan=4;
      tr.append(td);
      $('relations').append(tr);
    }
  }

  function draw(selected, follow) {
    nodeSelected = null;
    const state = getState(selected);
    const previous = selected ? getState(selected - 1) : null;
    const meta = graphMeta();
    renderTimeline(selected, follow);
    $('graphTitle').textContent = selected ? 'EUM M'+selected+' · after move '+selected : 'Initial EUM M₀';
    renderGraph(state, previous, meta);
    renderDetails(state, previous, meta, selected);
  }

  function resetZoom() {
    zoom = 1;
    nodeSelected = null;
  }
  return {draw, resetZoom, palette, el, kv, num};
}
