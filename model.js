/* Pure exported inference functions; works in browser and Node. */
(function(root) {
  "use strict";
  const avg = a => a.reduce((sum, v) => sum + v, 0) / a.length;
  const bucket = h => h <= 7 ? 0 : h <= 14 ? 1 : 2;
  function forecast(series, mode = "planned") {
    if (!["planned","none","all"].includes(mode)) throw new Error("Invalid promotion mode");
    const y = new Map(series.history.map(r => [r.index,r.units]));
    const o = series.origin, m = series.model;
    const mean7=avg(series.history.slice(-7).map(r=>r.units));
    const mean28=avg(series.history.slice(-28).map(r=>r.units));
    return series.future.map(r => {
      const t=r.index,h=r.horizon,lag=y.get(t-7*Math.ceil(h/7));
      const promo=mode==="planned"?r.promo:mode==="all"?1:0;
      const x=[t/365.25,Math.sin(2*Math.PI*t/7),Math.cos(2*Math.PI*t/7),
        Math.sin(2*Math.PI*t/365.25),Math.cos(2*Math.PI*t/365.25),
        promo,r.event,mean7,mean28,lag,h/28];
      const prediction=Math.max(0,m.intercept+x.reduce((sum,v,i)=>sum+(v-m.mean[i])/m.scale[i]*m.coef[i],0));
      const width=series.widths[bucket(h)];
      return {...r,promo,prediction,lower:Math.max(0,prediction-width),upper:prediction+width,baseline:lag};
    });
  }
  const api = {forecast,bucket};
  if(typeof module!=="undefined" && module.exports) module.exports=api;
  else root.DemandModel=api;
})(typeof globalThis!=="undefined"?globalThis:this);
