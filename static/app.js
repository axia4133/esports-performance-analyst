const $=id=>document.getElementById(id);
let state=null;
const pct=n=>(n*100).toFixed(1)+'%';
const signed=n=>(n>=0?'+':'')+Math.round(n).toLocaleString();
function element(tag,text,cls){const e=document.createElement(tag);e.textContent=text;if(cls)e.className=cls;return e}
function renderChart(){
 if(!state)return;
 const c=$('chart'),w=c.clientWidth,h=210,d=devicePixelRatio||1;c.width=w*d;c.height=h*d;const ctx=c.getContext('2d');ctx.scale(d,d);
 const rows=[...state.recent].reverse(),extent=Math.max(1000,...rows.map(r=>Math.abs(r.gold_diff15))),pad=45,right=12,top=12,bottom=25;
 const y=v=>top+(extent-v)/(2*extent)*(h-top-bottom),x=i=>pad+i/Math.max(1,rows.length-1)*(w-pad-right);
 ctx.font='10px system-ui';ctx.fillStyle='#96a9bb';ctx.textAlign='right';
 for(const v of [extent,extent/2,0,-extent/2,-extent]){ctx.strokeStyle=v===0?'#557282':'#233343';ctx.beginPath();ctx.moveTo(pad,y(v));ctx.lineTo(w-right,y(v));ctx.stroke();ctx.fillText((v/1000).toFixed(1)+'k',pad-6,y(v)+3)}
 ctx.strokeStyle='#5a8294';ctx.beginPath();rows.forEach((r,i)=>i?ctx.lineTo(x(i),y(r.gold_diff15)):ctx.moveTo(x(i),y(r.gold_diff15)));ctx.stroke();
 rows.forEach((r,i)=>{ctx.fillStyle=r.win?'#61e2c0':'#ff8398';ctx.beginPath();ctx.arc(x(i),y(r.gold_diff15),3.7,0,Math.PI*2);ctx.fill()});
 if(rows.length){ctx.fillStyle='#96a9bb';ctx.textAlign='left';ctx.fillText(rows[0].played_on,pad,h-6);ctx.textAlign='right';ctx.fillText(rows.at(-1).played_on,w-right,h-6)}
}
function renderPlayers(){
 if(!state)return;
 const query=$('player-search').value.trim().toLowerCase(), matches=state.players.filter(p=>[p.player,p.team_name,p.player_id].some(v=>v.toLowerCase().includes(query)));
 const current=state.players.find(p=>p.player_id===state.player);
 if(current&&!matches.some(p=>p.player_id===current.player_id))matches.unshift(current);
 $('player').replaceChildren(...matches.map(p=>{const o=element('option',p.player+' · '+p.team_name+' ('+p.matches+')');o.value=p.player_id;o.selected=p.player_id===state.player;return o}));
}
function render(data){
 state=data;$('source').textContent=data.source;
 const info=data.import_report||{},excluded=Object.values(info.excluded_games||{}).reduce((a,b)=>a+b,0);
 $('notice').textContent=data.source==='synthetic demo'?'Synthetic demonstration: all profiles and outcomes are simulated. Import an Oracle’s Elixir CSV for real-data analysis.':info.games.toLocaleString()+' eligible games · '+info.player_observations.toLocaleString()+' player observations · '+info.date_start+' to '+info.date_end+' · '+excluded+' games excluded; some players lack IDs. Predictions are retrospective, team-level and use only minute-15 statistics.';
 renderPlayers();
 $('player-details').textContent=data.profile.player+' · '+data.profile.team_name+' · '+data.profile.role+' (latest recorded role)';
 $('matches').textContent=data.profile.matches;$('rate').textContent=pct(data.profile.win_rate);$('gold').textContent=signed(data.profile.avg_gold_diff15);$('prob').textContent=pct(data.prediction.probability);
 const features=[['Personal gold differential','gold_diff15'],['Personal XP differential','xp_diff15'],['Personal CS differential','cs_diff15'],['Team gold differential','team_gold_diff15'],['Team XP differential','team_xp_diff15'],['Team CS differential','team_cs_diff15'],['Team kill differential','team_kill_diff15']];
 const wins=data.comparison.find(r=>r.win===1),losses=data.comparison.find(r=>r.win===0);
 $('compare').replaceChildren();const header=element('div','','feature-row');header.append(element('span','Minute 15'),element('b','Wins ('+(wins?.n??0)+')'),element('b','Losses ('+(losses?.n??0)+')'));$('compare').append(header);
 for(const [label,key] of features){const row=element('div','','feature-row');row.append(element('span',label),element('b',wins?wins[key].toFixed(1):'—'),element('b',losses?losses[key].toFixed(1):'—'));$('compare').append(row)}
 $('split').textContent=data.metrics.split.test+' held-out games';$('metrics').replaceChildren();for(const [key,label] of [['roc_auc','ROC AUC ↑'],['brier','Brier score ↓'],['accuracy','Accuracy ↑'],['log_loss','Log loss ↓']]){const block=element('div',label);block.append(element('strong',data.metrics.model[key].toFixed(4)),element('span','Baseline: '+data.metrics.baseline[key].toFixed(4)));$('metrics').append(block)}
 $('mode').options[1].disabled=!data.llm_enabled;renderChart();
}
let loadNonce=0;
async function load(player=''){const nonce=++loadNonce;try{const r=await fetch('/api/overview'+(player?'?player='+encodeURIComponent(player):''));if(!r.ok)throw Error('Unable to load player data');const payload=await r.json();if(nonce===loadNonce)render(payload)}catch(e){if(nonce===loadNonce)$('notice').textContent=e.message}}
$('player-search').addEventListener('input',renderPlayers);
$('player').addEventListener('change',()=>{$('answer').replaceChildren(element('div','Select a question for this player.','empty'));load($('player').value)});
$('mode').addEventListener('change',()=>{$('mode-label').textContent=$('mode').value.toUpperCase()});
window.addEventListener('resize',renderChart);
async function ask(q){if(!state)return;const player=state.player;$('submit').disabled=true;$('answer').replaceChildren(element('div','Analyzing evidence…','empty'));try{const r=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({player,question:q,mode:$('mode').value})});const result=await r.json();if(!r.ok)throw Error(result.detail||'Request failed');if(state.player!==player)return;$('answer').replaceChildren(element('h3',state.profile.player+' · '+result.mode.toUpperCase()),element('p',result.answer));for(const s of result.suggestions)$('answer').append(element('p',s));$('answer').append(element('div','Evidence: '+result.citations.join(' · ')+'\nTools: '+result.tool_trace.join(' → '),'trace'))}catch(e){$('answer').replaceChildren(element('p',e.message))}finally{$('submit').disabled=false}}
document.querySelectorAll('[data-q]').forEach(b=>b.addEventListener('click',()=>{$('question').value=b.dataset.q;ask(b.dataset.q)}));$('ask').addEventListener('submit',e=>{e.preventDefault();ask($('question').value)});load();
