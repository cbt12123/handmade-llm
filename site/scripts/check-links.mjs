import fs from 'node:fs';
import path from 'node:path';
import { documents, chapters, attachments, mathErrors } from '../src/lib/course.mjs';
const dist=path.resolve('dist');
const htmlFiles=[];
function walk(p){for(const e of fs.readdirSync(p,{withFileTypes:true})){const f=path.join(p,e.name);if(e.isDirectory())walk(f);else if(f.endsWith('.html'))htmlFiles.push(f);}}walk(dist);
const errors=[];let count=0;const cache=new Map();
for(const file of htmlFiles){const html=fs.readFileSync(file,'utf8');for(const match of html.matchAll(/\b(?:href|src)="([^"]+)"/g)){
  const url=match[1].replaceAll('&amp;','&');if(!url.startsWith('/')&&!url.startsWith('#'))continue;
  const parsed=new URL(url,'http://local/'+path.relative(dist,file).replaceAll('\\','/').replace(/index.html$/,''));
  let target=path.join(dist,decodeURIComponent(parsed.pathname));if(fs.existsSync(target)&&fs.statSync(target).isDirectory())target=path.join(target,'index.html');
  if(!fs.existsSync(target)){errors.push({file:path.relative(dist,file),url,reason:'missing file'});continue;}
  count++;
  if(parsed.hash&&target.endsWith('.html')){
    let text=cache.get(target);if(!text){text=fs.readFileSync(target,'utf8');cache.set(target,text);}
    const id=decodeURIComponent(parsed.hash.slice(1));if(!text.includes(`id="${id}"`))errors.push({file:path.relative(dist,file),url,reason:'missing anchor'});
  }
}}
const report={chapters:chapters.length,documents:documents.length,attachmentPages:attachments.length,htmlPages:htmlFiles.length,linksChecked:count,formulaErrors:mathErrors.length,errors};
fs.writeFileSync('dist/site-checks.json',JSON.stringify(report,null,2));console.log(JSON.stringify(report,null,2));
if(chapters.length!==36||errors.length||mathErrors.length)process.exit(1);
