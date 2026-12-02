export const transform=(a,v)=>[a[0]*v[0]+a[1]*v[1],a[2]*v[0]+a[3]*v[1]];
export const gradientStep=(w,rate)=>({before:w,gradient:2*(w-1),after:w-rate*2*(w-1),loss:(w-rate*2*(w-1)-1)**2});
export function random(seed){let x=seed>>>0;x^=x<<13;x^=x>>>17;x^=x<<5;return {seed:x>>>0,value:(x>>>0)/4294967296};}
export function sample(seed,p,n){let hits=0;const results=[];for(let i=0;i<n;i++){const next=random(seed);seed=next.seed;const hit=next.value<p;hits+=Number(hit);results.push(hit);}return {seed,hits,results};}
export function broadcast(a,b){const rank=Math.max(a.length,b.length),aa=Array(rank-a.length).fill(1).concat(a),bb=Array(rank-b.length).fill(1).concat(b),shape=[];for(let i=0;i<rank;i++){if(aa[i]!==bb[i]&&aa[i]!==1&&bb[i]!==1)return {valid:false,aligned:[aa,bb],axis:i};shape.push(Math.max(aa[i],bb[i]));}return {valid:true,shape,aligned:[aa,bb]};}
export function broadcastCells(a,b){const check=broadcast(a,b);if(!check.valid)return check;const shape=check.shape,rows=shape.length===1?1:shape[0],cols=shape.at(-1);const aa=check.aligned[0],bb=check.aligned[1];const index=(dims,r,c)=>dims.length===1?c%dims[0]:(r%dims[0])*dims[1]+c%dims[1];return {...check,cells:Array.from({length:rows*cols},(_,i)=>{const r=Math.floor(i/cols),c=i%cols,ai=index(aa,r,c),bi=index(bb,r,c);return {r,c,ai,bi,a:ai+1,b:10*(bi+1),sum:ai+1+10*(bi+1)};})};}
export function pool(values,position){const r=Math.floor(position/2)*2,c=position%2*2,indices=[r*4+c,r*4+c+1,(r+1)*4+c,(r+1)*4+c+1];let winner=indices[0];for(const index of indices)if(values[index]>values[winner])winner=index;return {indices,winner,value:values[winner]};}
export function attention(q,keys,values,query=0,causal=false){const raw=keys.map(k=>k.reduce((sum,x,i)=>sum+x*q[i],0)/Math.sqrt(q.length));const scores=raw.map((v,i)=>causal&&i>query?-Infinity:v),max=Math.max(...scores),exps=scores.map(v=>Math.exp(v-max)),sum=exps.reduce((a,b)=>a+b,0),weights=exps.map(v=>v/sum);return {scores,weights,output:values[0].map((_,d)=>weights.reduce((s,w,i)=>s+w*values[i][d],0))};}
export function cacheStep(prompt,step){const length=prompt+step,uncached=Array.from({length:step+1},(_,i)=>prompt+i).reduce((a,b)=>a+b,0);return {length,newKV:step===0?prompt:1,cachedTotal:length,uncachedTotal:uncached,scoreCount:length};}
export function reduction(values,round){let current=[...values];const levels=[current];for(let k=0;k<round&&current.length>1;k++){current=Array.from({length:current.length/2},(_,i)=>current[2*i]+current[2*i+1]);levels.push(current);}return {current,levels};}
export const agentTrace=(route)=>route==='blocked'?[
  ['输入','请求学习助手执行任意系统命令。','只演示越界请求判断，不实际执行命令。'],
  ['Rules 检查','请求超出课程问答与练习的允许范围。','规则应由程序校验，不能只靠提示词。'],
  ['结束','拒绝调用工具，说明允许的学习任务。','工具调用数：0。']
]:[
  ['输入','问题：卷积输出尺寸怎样计算？','任务状态：等待解释。'],
  ['Rules 检查','允许课程问答；回答需注明来源，不能编造实验成绩。','这是确定的流程示意，不调用真实模型。'],
  ['选择 Skill','选择 explain：先给公式，解释符号，再给数值例子。','Skill 描述处理方法，不替代来源证据。'],
  ['Knowledge 检索','模拟检索到第 11 章 11.4：输出尺寸、步长与补边。','此来源和摘录在演示中预先指定，不是实时检索。'],
  ['工具返回','已知 W=5、K=3、P=0、S=1，计算得到输出宽度 3。','模拟的计算工具返回 3；没有运行 Python 或外部工具。'],
  ['组织回答','宽度为 ⌊(W+2P−K)/S⌋+1；代入后为 3。二维输出为 3×3。','引用：第 11 章 11.4；提示读者检查高度是否相同。'],
  ['检查与保存状态','检查公式、数值、来源；记录本次问题与补读章节。','演示仅保存在当前页面内存；真实持久化见本章源码。']
];
