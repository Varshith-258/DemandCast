const assert = require("node:assert/strict");
require("./forecast-data.js");
const {forecast}=require("./model.js");
let count=0;
for (const s of globalThis.DEMANDCAST.series){
  const planned=forecast(s),none=forecast(s,"none"),all=forecast(s,"all");
  assert.equal(planned.length,28);
  for(let i=0;i<28;i++){
    for(const k of ["prediction","baseline","lower","upper"])assert.ok(Math.abs(planned[i][k]-s.future[i][k])<1e-8, s.id+" "+i+" "+k);
    assert.equal(none[i].promo,0);assert.equal(all[i].promo,1);
    assert.ok(all[i].prediction>none[i].prediction);count++;
  }
  assert.throws(()=>forecast(s,"invalid"));
}
console.log(count+" planned forecasts match Python; scenario checks passed.");
