import assert from 'node:assert/strict';
import {makeState,outputSize,valueAt,advance} from '../src/lib/convolution.mjs';
let cases=0;
for(const stride of [1,2])for(const padding of [0,1])for(const bias of [-3,0,2]){
  const s=makeState();Object.assign(s,{stride,padding,bias,input:Array.from({length:25},(_,i)=>(i*7)%19-9),kernel:[2,-1,3,0,-2,1,-3,2,1]});
  const padded=Array.from({length:5+padding*2},(_,r)=>Array.from({length:5+padding*2},(_,c)=>s.input[(r-padding)*5+c-padding]));
  for(let r=0;r<padded.length;r++)for(let c=0;c<padded.length;c++)if(r<padding||r>=5+padding||c<padding||c>=5+padding)padded[r][c]=0;
  const expected=[];
  for(let r=0;r+3<=padded.length;r+=stride)for(let c=0;c+3<=padded.length;c+=stride){let y=bias;for(let u=0;u<3;u++)for(let v=0;v<3;v++)y+=padded[r+u][c+v]*s.kernel[u*3+v];expected.push(y);}
  assert.equal(expected.length,outputSize(s)**2);
  assert.deepEqual(expected,expected.map((_,i)=>valueAt(s,i)));
  let calls=0;while(!s.done){advance(s);assert.ok(++calls<300);}
  assert.equal(s.position,expected.length-1);assert.equal(s.phase,10);assert.equal(calls,expected.length*11-1);
  const before=JSON.stringify(s);advance(s);assert.equal(JSON.stringify(s),before);cases++;
}
const identity=makeState();identity.padding=1;identity.kernel=[0,0,0,0,1,0,0,0,0];
assert.deepEqual(identity.input,identity.input.map((_,i)=>valueAt(identity,i)));
const ones=makeState();ones.input.fill(1);ones.kernel.fill(1);ones.padding=1;ones.bias=2;
assert.equal(valueAt(ones,0),6);assert.equal(valueAt(ones,1),8);assert.equal(valueAt(ones,12),11);
console.log(`${cases} cross-correlation and state-machine cases passed; identity and padding fixtures passed.`);
