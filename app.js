"use strict";
const $ = id => document.getElementById(id);
const data = globalThis.DEMANDCAST;
const pct = v => v===null ? "—" : (100*v).toFixed(1)+"%";
const fmt = v => Math.round(v).toLocaleString("en-US");
let current=[];
for(const s of data.series){const option=document.createElement("option");option.value=s.id;option.textContent=s.label+" · "+s.store;$("series").append(option)}
function selected(){return data.series.find(s=>s.id===$("series").value)||data.series[0]}
function cell(text,cls){const td=document.createElement("td");td.textContent=text;if(cls)td.className=cls;return td}
function replaceRows(el,rows){el.replaceChildren(...rows.map(values=>{const tr=document.createElement("tr");values.forEach(v=>tr.append(Array.isArray(v)?cell(v[0],v[1]):cell(v)));return tr}))}
function render(){
  const s=selected(), horizon=Number($("horizon").value), mode=$("scenario").value;
  current=DemandModel.forecast(s,mode).slice(0,horizon);
  const m=s.metrics, sum=current.reduce((a,r)=>a+r.prediction,0);
  $("total").textContent=fmt(sum);$("total-description").textContent=horizon+" days · "+$("scenario").selectedOptions[0].textContent;
  $("wape").textContent=pct(m.wape);$("wape-desc").textContent="Baseline "+pct(m.baseline_wape)+" · "+m.n+" test days";
  $("coverage").textContent=pct(m.coverage);$("gain").textContent=m.baseline_wape?pct((m.baseline_wape-m.wape)/m.baseline_wape):"—";
  $("chart-title").textContent=s.label+" demand forecast";
  $("chart-subtitle").textContent="Last 56 observed days + "+horizon+" forecast days · "+s.store;
  $("chart-summary").textContent="Forecast: "+fmt(sum)+" units total; daily point estimates range from "+fmt(Math.min(...current.map(r=>r.prediction)))+" to "+fmt(Math.max(...current.map(r=>r.prediction)))+" units. Shading indicates empirically calibrated daily bounds.";
  replaceRows($("daily"),current.map(r=>[r.date,[r.promo?"Yes":"No",r.promo?"promo":""],fmt(r.prediction),fmt(r.lower),fmt(r.upper)]));
  replaceRows($("folds"),s.folds.map(f=>[f.origin,f.metrics.mae.toFixed(1),pct(f.metrics.wape),pct(f.metrics.baseline_wape),pct(f.metrics.coverage)]));
  $("test-count").textContent=m.n+" test predictions";$("train-end").textContent=data.splits.train_end;$("cal-end").textContent=data.splits.calibration_end;$("test-end").textContent=data.splits.test_end;
  draw();
}
function draw(){
  const chart=$("chart"),r=chart.getBoundingClientRect(),dpr=Math.min(2,devicePixelRatio||1);
  if(!r.width||!r.height||!current.length)return;
  chart.width=Math.round(r.width*dpr);chart.height=Math.round(r.height*dpr);
  const ctx=chart.getContext("2d");ctx.scale(dpr,dpr);
  const w=r.width,h=r.height,m={l:45,r:14,t:22,b:29},pw=w-m.l-m.r,ph=h-m.t-m.b;
  const history=selected().history.slice(-56),series=current,n=history.length+series.length;
  const vals=[...history.map(x=>x.units),...series.flatMap(x=>[x.upper,x.lower,x.baseline])];
  const top=Math.ceil(Math.max(...vals)/50)*50, bottom=Math.max(0,Math.floor(Math.min(...vals)/50)*50);
  const range=Math.max(50,top-bottom),x=i=>m.l+i*pw/(n-1),y=v=>m.t+(top-v)*ph/range;
  ctx.font="11px system-ui";ctx.textBaseline="middle";
  for(let i=0;i<=4;i++){
    const v=bottom+i*range/4,pos=y(v);ctx.strokeStyle="#2b3b50";ctx.beginPath();ctx.moveTo(m.l,pos);ctx.lineTo(w-m.r,pos);ctx.stroke();ctx.fillStyle="#99abc0";ctx.textAlign="right";ctx.fillText(Math.round(v),m.l-8,pos);
  }
  const start=history.length-1;ctx.fillStyle="#67e8b40b";ctx.fillRect(x(start),m.t,w-m.r-x(start),ph);
  ctx.beginPath();series.forEach((p,i)=>i?ctx.lineTo(x(history.length+i),y(p.upper)):ctx.moveTo(x(history.length+i),y(p.upper)));[...series].reverse().forEach((p,i)=>ctx.lineTo(x(n-1-i),y(p.lower)));ctx.closePath();ctx.fillStyle="#67e8b43a";ctx.fill();
  function line(points,color,dash=[]){ctx.strokeStyle=color;ctx.lineWidth=2.2;ctx.setLineDash(dash);ctx.beginPath();points.forEach(([i,v],j)=>j?ctx.lineTo(x(i),y(v)):ctx.moveTo(x(i),y(v)));ctx.stroke();ctx.setLineDash([])}
  line(history.map((r,i)=>[i,r.units]),"#77b5ff");line([[start,history[start].units],...series.map((r,i)=>[i+history.length,r.prediction])],"#67e8b4");line(series.map((r,i)=>[i+history.length,r.baseline]),"#eabf86",[4,5]);
  ctx.strokeStyle="#7590a8";ctx.setLineDash([3,4]);ctx.beginPath();ctx.moveTo(x(start),m.t);ctx.lineTo(x(start),h-m.b);ctx.stroke();ctx.setLineDash([]);
  ctx.fillStyle="#a8c1d2";ctx.textAlign="center";ctx.fillText("Origin",x(start),10);
  let ticks=[0,Math.floor(start/2),start,n-1];ticks.forEach((i,j)=>{const date=(i<history.length?history[i]:series[i-history.length]).date;ctx.textAlign=j===0?"left":j===ticks.length-1?"right":"center";ctx.fillText(date.slice(5),x(i),h-13)})
}
$("download").addEventListener("click",()=>{const lines=["date,promotion,prediction,lower,upper,weekly_baseline",...current.map(r=>[r.date,r.promo,r.prediction.toFixed(3),r.lower.toFixed(3),r.upper.toFixed(3),r.baseline.toFixed(3)].join(","))];const blob=new Blob([lines.join("\n")+"\n"],{type:"text/csv;charset=utf-8"});const url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download="demandcast-"+selected().id+"-"+$("scenario").value+".csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)});
for(const id of ["series","scenario","horizon"])$(id).addEventListener("change",render);
window.addEventListener("resize",draw);
render();
