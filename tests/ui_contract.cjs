// Executes actual frontend functions in a deterministic DOM stub.
// This checks the navigation contract, not browser rendering.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const ctx={document:{documentElement:{dataset:{}},querySelector:()=>({})},localStorage:{getItem:()=>null},console, setTimeout,clearTimeout};
vm.createContext(ctx);
const js=fs.readFileSync('static/app.js','utf8').replace(/\(async\(\)=>\{try\{user=await api\('\/api\/me'\);await home\(\)\}catch\{auth\(\)\}\}\)\(\);\s*$/,'');
vm.runInContext(js,ctx);
const result=vm.runInContext(`
project={state:{dataset:null,completed:[],results:{},versions:[],job:{status:"idle"}}};
const before=stages.every(x=>!allowed(x));
const disabled=(nav().match(/disabled title=/g)||[]).length;
st().dataset={id:"validated"};
const after=allowed("profile")&&!allowed("task")&&!allowed("train");
st().completed.push("profile");
const next=allowed("task")&&!allowed("clean");
const encoded=esc('<img src=x onerror=alert(1)>')==='&lt;img src=x onerror=alert(1)&gt;';
({before,disabled,after,next,encoded})
`,ctx);
assert.equal(result.before,true);assert.equal(result.disabled,13);assert.equal(result.after,true);assert.equal(result.next,true);assert.equal(result.encoded,true);
console.log('PASS: 5 frontend contract assertions (all 13 gates, generated disabled controls, upload unlock, sequential unlock, escaped user text).');
