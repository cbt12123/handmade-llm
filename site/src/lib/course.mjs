import { githubFileUrl } from './repository.mjs';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import MarkdownIt from 'markdown-it';
import katex from 'katex';
import hljs from 'highlight.js';
import GithubSlugger from 'github-slugger';

export const root = path.resolve(process.env.COURSE_ROOT || '..');
const walk = (dir) => fs.readdirSync(dir, { withFileTypes: true }).flatMap(e => e.isDirectory() ? walk(path.join(dir,e.name)) : [path.join(dir,e.name)]);
const relative = (p) => path.relative(root,p).replaceAll('\\','/');
const read = (p) => fs.readFileSync(path.join(root,p),'utf8').replace(/^\uFEFF/,'');
const hash = (p) => crypto.createHash('sha256').update(p).digest('hex').slice(0,12);
export const escape = (s) => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
export const shortTitle = (s) => s.replace(/^第\s*\d+\s*章\s*[：:]?\s*|^\d+[.、\s]+/,'').replace(/^附录\s*[：:]\s*/,'');
const parts = ['第一部分-Python与计算基础','第二部分-面向机器学习的数学基础','第三部分-机器学习与深度学习','第四部分-大模型与部署','第五部分-Agent','第六部分-NVIDIA算子开发','第七部分-扩展应用与探索'];
const brief = ['从变量与循环开始，学会组织程序、处理数据与绘图。','用具体数值理解微积分、向量、概率与算法。','从评价方法出发，手写网络，再学习 CNN、NLP 与 Transformer。','理解语言模型，完成本地推理、HTTP 服务与部署评价。','用 Rules、Skills、Knowledge 组装课程学习助手。','从 GPU 执行到融合算子，把优化接入真实模型推理。','围绕完整应用探索模型部署、服务化与优化。'];
const mdPaths = ['README.md', ...parts.flatMap(p => walk(path.join(root,p)).filter(f=>f.endsWith('.md')).map(relative)), ...['附录','assets','data'].flatMap(p => walk(path.join(root,p)).filter(f=>f.endsWith('.md')).map(relative))];
export const documents = mdPaths.map(source => {
  const content=read(source), pi=parts.indexOf(source.split('/')[0]);
  const match=pi>=0 && path.basename(source).match(/^(\d+)-/);
  const appendix=source.startsWith('附录/');
  const number=match ? Number(match[1]) : undefined;
  const kind=source==='README.md'?'overview':number?'chapter':pi>=0?'guide':appendix?'appendix':source.startsWith('assets/practice/')?'practice':'attachment';
  const slug=kind==='overview'?'overview':kind==='chapter'?`chapter/${String(number).padStart(2,'0')}`:kind==='guide'?`guide/${pi+1}`:appendix?`appendix/${path.basename(source).slice(0,2)}`:`resource/${hash(source)}`;
  return { source, content, part: pi+1, number, kind, slug, url:`/${slug}/`, title:content.match(/^#\s+(.+)$/m)?.[1]||path.basename(source), toc:[] };
});
export const chapters=documents.filter(d=>d.kind==='chapter').sort((a,b)=>a.number-b.number);
export const groups=parts.map((p,i)=>({number:i+1,name:p.split('-').slice(1).join('-'),folder:p,brief:brief[i],chapters:chapters.filter(c=>c.part===i+1),guide:documents.find(d=>d.kind==='guide'&&d.part===i+1)}));
export const appendices=documents.filter(d=>d.kind==='appendix').sort((a,b)=>a.source.localeCompare(b.source));
export const practice=documents.filter(d=>d.kind==='practice').sort((a,b)=>a.source.localeCompare(b.source));
const allowed = new Set(['.md','.py','.cu','.cuh','.cpp','.h','.json','.txt','.csv','.tsv','.yaml','.yml','.toml','.sh','.png','.jpg','.jpeg','.svg','.pdf','.ipynb','.html']);
const files = ['images','script','assets','data','outputs/environment','outputs/learning','outputs/part02','outputs/part03','outputs/part04','outputs/part05','outputs/part06','outputs/part07','output/pdf','tools'].flatMap(p=>fs.existsSync(path.join(root,p))?walk(path.join(root,p)):[])
  .filter(p=>allowed.has(path.extname(p).toLowerCase())||path.basename(p).startsWith('Dockerfile'))
  .filter(p=>!relative(p).startsWith('outputs/part06/build/')&&!/^outputs\/part06\/trace-/.test(relative(p)))
  .filter(p=>!relative(p).startsWith('outputs/part07/build/')&&!relative(p).startsWith('outputs/part07/pdf-qa/'))
  .filter(p=>!p.includes('__pycache__')&&!p.includes('node_modules'))
  .filter(p=>!relative(p).startsWith('output/pdf/')||relative(p)==='output/pdf/course-complete.pdf')
  .filter(p=>!relative(p).startsWith('tools/')||relative(p)==='tools/check_environment.py');
export const publicFiles = files.map(relative).filter(p=>!p.endsWith('.md')||mdPaths.includes(p));
const textExt=new Set(['.py','.cu','.cuh','.cpp','.h','.json','.txt','.csv','.tsv','.yaml','.yml','.toml','.sh','.ipynb']);
export const attachments=publicFiles.filter(p=>textExt.has(path.extname(p))||path.basename(p).startsWith('Dockerfile')).map(source=>({source,slug:`file/${hash(source)}`,url:`/file/${hash(source)}/`,title:path.basename(source),kind:'file',content:read(source),toc:[]}));
const lookup=new Map([...documents,...attachments].map(d=>[d.source,d]));
const publicSet=new Set(publicFiles);
export const rawUrl = (p) => '/files/'+p.split('/').map(encodeURIComponent).join('/');
export function prepare(){
  const projectRoot=path.resolve(fileURLToPath(new URL('../../',import.meta.url)));
  if(path.resolve('.')!==projectRoot)throw new Error('请在 site 目录运行构建');
  const publicDir=path.join(projectRoot,'public');
  fs.rmSync(publicDir,{recursive:true,force:true});
  fs.mkdirSync('public/files',{recursive:true});
  fs.writeFileSync('public/favicon.svg','<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40"><rect width="40" height="40" rx="10" fill="#246b50"/><text x="20" y="29" text-anchor="middle" font-family="serif" font-size="30" fill="white">∑</text></svg>');
  for(const p of publicFiles){const dest=path.join('public/files',p);fs.mkdirSync(path.dirname(dest),{recursive:true});fs.copyFileSync(path.join(root,p),dest);}
  fs.cpSync('node_modules/katex/dist','public/katex',{recursive:true});
  fs.writeFileSync('public/course-manifest.json',JSON.stringify({chapters:chapters.length,documents:documents.map(({source,url,title,kind})=>({source,url,title,kind})),attachments:attachments.map(({source,url})=>({source,url})),files:publicFiles},null,2));
}
function rewrite(url,source){
  if(!url||/^(?:[a-z]+:|\/\/|#)/i.test(url))return url;
  const [pathname,fragment]=url.split('#');
  const clean=decodeURIComponent(pathname.split('?')[0]);
  const target=path.posix.normalize(path.posix.join(path.posix.dirname(source),clean));
  if(lookup.has(target))return lookup.get(target).url+(fragment?'#'+fragment:'');
  if(publicSet.has(target))return rawUrl(target)+(fragment?'#'+fragment:'');
  // A directory link opens a generated resource listing, including source files.
  if(fs.existsSync(path.join(root,target))&&fs.statSync(path.join(root,target)).isDirectory())return '/resources/?folder='+encodeURIComponent(target);
  return githubFileUrl(target)+(fragment?'#'+fragment:'');
}
export const mathErrors=[];
function math(value,display,source){try{return katex.renderToString(value,{displayMode:display,throwOnError:true,strict:'ignore',trust:false,output:'htmlAndMathml'});}catch(error){mathErrors.push({source,value,error:String(error)});throw new Error(`公式渲染失败 ${source}: ${error.message}`);}}
export function render(doc){
  if(doc.kind==='file'){
    const language=path.extname(doc.source)==='.json'?'json':path.extname(doc.source)==='.py'?'python':path.extname(doc.source)==='.cu'?'cpp':'plaintext';
    const code=hljs.getLanguage(language)?hljs.highlight(doc.content,{language}).value:escape(doc.content);
    return `<h1 data-pagefind-meta="title">${escape(doc.title)}</h1><p class="source-path">${escape(doc.source)}</p><pre><code class="hljs language-${language}">${code}</code></pre>`;
  }
  const md=new MarkdownIt({html:false,linkify:true,highlight:(str,language)=>hljs.getLanguage(language)?hljs.highlight(str,{language}).value:escape(str)});
  md.inline.ruler.before('backticks','github_math',(state,silent)=>{
    if(!state.src.startsWith('$`',state.pos))return false;
    const end=state.src.indexOf('`$',state.pos+2);if(end<0)return false;
    if(!silent){const token=state.push('course_math','',0);token.content=state.src.slice(state.pos+2,end);}
    state.pos=end+2;return true;
  });
  md.renderer.rules.course_math=(tokens,i)=>math(tokens[i].content,false,doc.source);
  const fence=md.renderer.rules.fence;
  md.renderer.rules.fence=(tokens,i,options,env,self)=>tokens[i].info.trim()==='math'?`<div class="formula">${math(tokens[i].content,true,doc.source)}</div>`:fence(tokens,i,options,env,self);
  const tokens=md.parse(doc.content,{}),slugger=new GithubSlugger();doc.toc=[];
  function fix(ts){for(let i=0;i<ts.length;i++){
    const t=ts[i];
    if(t.type==='heading_open'){
      const inline=ts[i+1];const text=inline.children?.map(c=>c.content).join('')||inline.content;
      const id=slugger.slug(text);t.attrSet('id',id);if(t.tag==='h1')t.attrSet('data-pagefind-meta','title');
      doc.toc.push({id,text,level:Number(t.tag.slice(1))});
    }
    if(t.type==='link_open')t.attrSet('href',rewrite(t.attrGet('href'),doc.source));
    if(t.type==='image'){t.attrSet('src',rewrite(t.attrGet('src'),doc.source));t.attrSet('loading','lazy');t.attrSet('decoding','async');}
    if(t.children)fix(t.children);
  }}fix(tokens);
  let html=md.renderer.render(tokens,md.options,{});
  // Keep answer targets and complete reference text, while letting readers reveal one answer at a time.
  if(doc.kind==='practice')html=html.replace(/<h2 id="([^"]*参考答案[^"]*)">([^<]*参考答案[^<]*)<\/h2>([\s\S]*?)(?=<h2 |$)/g,(_,id,title,body)=>`<details class="answer" id="${id}"><summary>${title}</summary>${body}</details>`);
  return html;
}
