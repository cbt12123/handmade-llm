// The state machine separates nine multiplications, bias addition, and window movement.
export function makeState(){return {input:Array.from({length:25},(_,i)=>i%5<2?0:1),kernel:[1,0,-1,1,0,-1,1,0,-1],stride:1,padding:0,bias:0,position:0,phase:0,done:false};}
export function outputSize(s){return Math.floor((5+2*s.padding-3)/s.stride)+1;}
export function termsAt(s,position){const n=outputSize(s),r=Math.floor(position/n)*s.stride-s.padding,c=position%n*s.stride-s.padding;return s.kernel.map((k,i)=>{const y=r+Math.floor(i/3),x=c+i%3;const value=y<0||y>=5||x<0||x>=5?0:s.input[y*5+x];return {x:value,k,product:value*k};});}
export function valueAt(s,position){return termsAt(s,position).reduce((sum,t)=>sum+t.product,s.bias);}
export function advance(s){if(s.done)return;if(s.phase<10){s.phase++;if(s.phase===10&&s.position===outputSize(s)**2-1)s.done=true;}else{s.position++;s.phase=0;}}
