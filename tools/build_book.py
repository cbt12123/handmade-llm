"""Build the complete Chinese course as portable XeLaTeX source.

Run from the repository root: python tools/build_book.py --compile
The generated source and PDF are under output/pdf; logs are under tmp/pdfs.
"""
from pathlib import Path
from urllib.parse import unquote, urlsplit, quote
import hashlib
import argparse
import json
import re
import shutil
import subprocess
import unicodedata
from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output/pdf'
PARSER = MarkdownIt('commonmark', {'html':False}).enable('table').use(dollarmath_plugin)
REPOSITORY = 'https://github.com/cbt12123/handmade-llm/blob/main/'
PARTS = sorted((p for p in ROOT.glob('第*部分*') if p.is_dir()),
               key=lambda p: {'一':1,'二':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8}[p.name[1]])
DOCS = [ROOT/'README.md', *[p for d in PARTS for p in sorted(d.glob('*.md'))],
        *sorted(ROOT.glob('附录/**/*.md')), *sorted(ROOT.glob('assets/**/*.md')),
        *sorted(ROOT.glob('data/**/*.md'))]
LABELS, IMAGES, COUNTS = {}, {}, {'math_blocks':0,'inline_math':0,'tables':0,'code_blocks':0}


def slug(text):
    text = re.sub(r'[`*_]', '', text.lower())
    return ''.join(c for c in text if c in ' -' or unicodedata.category(c)[0] in 'LN').replace(' ', '-')


def label(path, anchor=''):
    return 'doc-'+hashlib.sha256((path.relative_to(ROOT).as_posix()+'#'+anchor).encode()).hexdigest()[:16]


def tex(text):
    substitutions = {'\\':r'\textbackslash{}','{':r'\{','}':r'\}', '&':r'\&',
                     '%':r'\%','$':r'\$','#':r'\#','_':r'\_',
                     '~':r'\textasciitilde{}','^':r'\textasciicircum{}',
                     'ⁿ':r'\textsuperscript{n}','⁻':r'\textsuperscript{-}',
                     'ˣ':r'\textsuperscript{x}','ᵏ':r'\textsuperscript{k}',
                     '⁶':r'\textsuperscript{6}','₂':r'\textsubscript{2}',
                     '∈':r'\ensuremath{\in}','∪':r'\ensuremath{\cup}',
                     '∇':r'\ensuremath{\nabla}'}
    return ''.join(substitutions.get(c,c) for c in text)


def code(text):
    return r'\texttt{'+''.join(tex(c)+(r'\allowbreak{}' if c in '/\\_.-' else '') for c in text)+'}'


def math(text):
    # Chinese subscripts in the Markdown source need text-mode glyphs in XeTeX.
    text = re.sub(r'[\u4e00-\u9fff]+', lambda m:r'\text{'+m[0]+'}',text)
    return text


def tokens(path):
    source = path.read_text(encoding='utf-8')
    source = re.sub(r'\$`([^\n]*?)`\$',lambda m:'$'+m[1]+'$',source)
    return PARSER.parse(source)


for doc in DOCS:
    anchors, used = {}, {}
    ts = tokens(doc)
    for i,t in enumerate(ts):
        if t.type == 'heading_open':
            name = slug(ts[i+1].content)
            used[name] = used.get(name,0)+1
            anchor = name if used[name] == 1 else name+'-'+str(used[name]-1)
            anchors[anchor] = label(doc,anchor)
    LABELS[doc.resolve()] = anchors


def destination(href,path):
    parts = urlsplit(href)
    if parts.scheme or parts.netloc:
        return 'external',href
    target = (path.parent/unquote(parts.path)).resolve() if parts.path else path.resolve()
    anchor = unquote(parts.fragment)
    if target in LABELS:
        if anchor:
            if anchor not in LABELS[target]:
                raise ValueError(f'Missing PDF anchor: {path}: {href}')
            return 'internal',LABELS[target][anchor]
        return 'internal',label(target)
    if not target.is_file() or not target.is_relative_to(ROOT):
        raise ValueError(f'Missing or unsupported link: {path}: {href}')
    return 'external',REPOSITORY+quote(target.relative_to(ROOT).as_posix())+('#'+parts.fragment if parts.fragment else '')


def inline(children,path):
    out=[]
    for t in children or []:
        if t.type == 'text':out.append(tex(t.content).replace(r'\_',r'\_\allowbreak{}'))
        elif t.type == 'code_inline':out.append(code(t.content))
        elif t.type == 'math_inline':
            COUNTS['inline_math']+=1
            out.append(r'\allowbreak{}$'+math(t.content)+r'$\allowbreak{}')
        elif t.type in ('softbreak','hardbreak'):out.append(' ')
        elif t.type == 'strong_open':out.append(r'\textbf{')
        elif t.type == 'em_open':out.append(r'\emph{')
        elif t.type in ('strong_close','em_close'):out.append('}')
        elif t.type == 'link_open':
            kind,target=destination(t.attrGet('href'),path)
            out.append((r'\hyperref['+target+']{' if kind=='internal' else r'\href{'+tex(target)+'}{'))
        elif t.type == 'link_close':out.append('}')
        elif t.type == 'image':
            target=(path.parent/unquote(urlsplit(t.attrGet('src')).path)).resolve()
            if not target.is_file() or not target.is_relative_to(ROOT):raise ValueError('Image missing: '+str(target))
            if target not in IMAGES:
                name=hashlib.sha256(target.relative_to(ROOT).as_posix().encode()).hexdigest()[:16]+target.suffix
                IMAGES[target]='figures/'+name
                shutil.copy2(target,OUT/IMAGES[target])
            out.append('\n'+r'\begin{center}\includegraphics[width=\linewidth,height=.53\textheight,keepaspectratio]{'+IMAGES[target]+r'}\par\small '+tex(t.content)+r'\end{center}'+'\n')
        else:raise ValueError('Unsupported inline token '+t.type)
    return ''.join(out)


def render(path,mode='chapter'):
    ts=tokens(path);out=[];i=0;used={}
    while i<len(ts):
        t=ts[i]
        if t.type=='heading_open':
            raw=ts[i+1].content;level=int(t.tag[1]);anchor=slug(raw);used[anchor]=used.get(anchor,0)+1
            if used[anchor]>1:anchor+='-'+str(used[anchor]-1)
            title=inline(ts[i+1].children,path)
            if level==1:
                if mode=='chapter':
                    title=re.sub(r'^第\s*\d+\s*章\s*[:：]?\s*','',title)
                    title=re.sub(r'^\d{1,2}\s+','',title)
                    title=re.sub(r'^附录\s*[:：]\s*','',title)
                    command='chapter'
                elif mode=='front':command='chapter*'
                elif mode=='guide':title='本部分阅读与运行';command='chapter*'
                else:command='section'
            else:
                offset=1 if mode=='attachment' else 0
                command=['section','subsection','subsubsection','paragraph','subparagraph'][min(4,level-2+offset)]+'*'
            out.append('\\'+command+'{'+title+'}'+r'\label{'+label(path,anchor)+'}')
            if level==1:
                # File links must land at the heading, not at the preceding page.
                out.append(r'\label{'+label(path)+'}')
                if command=='chapter*':out.append(r'\addcontentsline{toc}{chapter}{'+title+'}')
            elif level<=3:
                out.append(r'\addcontentsline{toc}{'+command.rstrip('*')+'}{'+title+'}')
            i+=3;continue
        if t.type=='fence':
            if t.info.strip()=='math':
                COUNTS['math_blocks']+=1;out.append('\n\\[\n'+math(t.content.strip())+'\n\\]\n')
            else:
                COUNTS['code_blocks']+=1
                out.append('\n'+r'\begin{Verbatim}[fontsize=\small,breaklines=true,breakanywhere=true,frame=single,rulecolor=\color{CodeBorder},framesep=2.5mm]'+'\n'+t.content.rstrip()+'\n'+r'\end{Verbatim}'+'\n')
        elif t.type=='table_open':
            COUNTS['tables']+=1;rows=[];row=[];head=False;headers=[];j=i+1
            while ts[j].type!='table_close':
                if ts[j].type=='thead_open':head=True
                elif ts[j].type=='thead_close':head=False
                elif ts[j].type=='tr_open':row=[]
                elif ts[j].type=='inline':row.append(inline(ts[j].children,path))
                elif ts[j].type=='tr_close':
                    if head:headers.append(row)
                    else:rows.append(row)
                j+=1
            n=len(headers[0]);width=(1-.028*n)/n
            spec=''.join(r'>{\raggedright\arraybackslash}p{'+f'{width:.4f}'+r'\linewidth}' for _ in range(n))
            header=' & '.join(r'\textbf{'+x+'}' for x in headers[0])+r' \\'
            out.append('\n'+r'\begingroup\small\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.35}'+'\n'+r'\begin{longtable}{'+spec+'}\n'+r'\toprule'+'\n'+header+'\n'+r'\midrule\endfirsthead'+'\n'+r'\toprule'+'\n'+header+'\n'+r'\midrule\endhead\bottomrule\endfoot'+'\n')
            out.extend(' & '.join(row)+r' \\'+'\n' for row in rows)
            out.append(r'\end{longtable}\endgroup'+'\n');i=j
        elif t.type=='inline':out.append(inline(t.children,path))
        elif t.type=='paragraph_open':out.append('\n')
        elif t.type=='paragraph_close':out.append('\n\n')
        elif t.type=='bullet_list_open':out.append(r'\begin{itemize}'+'\n')
        elif t.type=='bullet_list_close':out.append(r'\end{itemize}'+'\n')
        elif t.type=='ordered_list_open':
            start=t.attrGet('start') or 1;out.append(r'\begin{enumerate}[start='+str(start)+']\n')
        elif t.type=='ordered_list_close':out.append(r'\end{enumerate}'+'\n')
        elif t.type=='list_item_open':out.append(r'\item ')
        elif t.type=='list_item_close':out.append('\n')
        elif t.type=='blockquote_open':out.append(r'\begin{quote}'+'\n')
        elif t.type=='blockquote_close':out.append(r'\end{quote}'+'\n')
        else:raise ValueError('Unsupported block token '+t.type)
        i+=1
    return '\n'.join(out)


PREAMBLE=r'''\documentclass[UTF8,zihao=-4,openany,oneside,fontset=windows]{ctexbook}
\usepackage[a4paper,top=23mm,bottom=23mm,left=24mm,right=22mm,headheight=16pt]{geometry}
\usepackage{fontspec,unicode-math}
\setmainfont{TeX Gyre Pagella}
\setsansfont{TeX Gyre Heros}
\setmonofont{Consolas}[Scale=0.88]
\setCJKmainfont{SimSun}[BoldFont=Microsoft YaHei]
\setCJKsansfont{Microsoft YaHei}
\setCJKmonofont{Microsoft YaHei}[Scale=0.88]
\setmathfont{Latin Modern Math}
\usepackage{amsmath,graphicx,xcolor,longtable,booktabs,array,enumitem,fvextra,fancyhdr,xurl,needspace}
\definecolor{Ink}{HTML}{16324F}
\definecolor{Accent}{HTML}{24608D}
\definecolor{CodeBorder}{HTML}{CDD5DD}
\usepackage[colorlinks=true,linkcolor=Accent,urlcolor=Accent,bookmarksnumbered=true,bookmarksopen=false]{hyperref}
\hypersetup{pdftitle={从Python基础到大模型应用与算子开发},pdfauthor={cbt12123},pdfsubject={完整教程、练习与工程附件}}
\setlength{\parindent}{2em}
\setlength{\parskip}{3pt}
\linespread{1.2}
\setlist{nosep,leftmargin=2em,topsep=5pt}
\tolerance=9999
\setlength{\emergencystretch}{8em}
\relpenalty=50\binoppenalty=50
\makeatletter
\renewcommand{\@pnumwidth}{3em}
\renewcommand{\@tocrmarg}{4em}
\makeatother
\ctexset{chapter={format=\LARGE\bfseries\sffamily\color{Ink},beforeskip=8pt,afterskip=24pt},section={format=\Large\bfseries\sffamily\color{Ink}},subsection={format=\large\bfseries\sffamily}}
\setcounter{tocdepth}{1}
\setcounter{secnumdepth}{0}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small\sffamily 从Python基础到大模型应用与算子开发}
\fancyhead[R]{\small\thepage}
\renewcommand{\headrulewidth}{0pt}
\fancypagestyle{plain}{\fancyhf{}\fancyfoot[C]{\thepage}\renewcommand{\headrulewidth}{0pt}}
\begin{document}
\begin{titlepage}
\vspace*{22mm}
{\sffamily\large\color{Accent} 完整教程 · 七部分 · 扩展应用与探索\par}
\vspace{14mm}
{\sffamily\Huge\bfseries\color{Ink} 从Python基础\par 到大模型应用\par 与算子开发\par}
\vspace{16mm}
{\Large Python · 数学 · 机器学习\par CNN · NLP · 大模型部署\par Agent · NVIDIA算子\par}
\vfill
{\large 包含36章正文、学习附录、70道练习与完整文档附件\par}
\vspace{6mm}
{\large cbt12123\par}
{\small 本地编译版 · 2026年12月2日\par}
\end{titlepage}
\frontmatter
\chapter*{合订版阅读说明}
\addcontentsline{toc}{chapter}{合订版阅读说明}
本书汇集当前教程的全部Markdown文档：七部分36章正文、各部分运行指南、学习附录、补充练习、完整规则与技能，以及数据说明。正文公式与原始插图保留，目录和文内章节引用可点击跳转。

代码、JSON报告、数据和模型权重仍按原项目目录使用；它们不是新增的正文文档。PDF中的相关文件链接指向GitHub的main分支。实际运行应打开源码项目，并按对应章节选择环境；不要把PDF中因排版换行的长命令直接当作独立命令。

本书包含真实实验失败与能力限制。作者报告不等于读者本机结果，自动通过率不等于回答内容正确，局部算子加速不等于完整推理收益。
\tableofcontents
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile',action='store_true',help='Compile three times with the installed XeLaTeX')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'figures').mkdir(exist_ok=True)
    body=[PREAMBLE];included=[]
    def include(path,mode='chapter'):
        body.append(render(path,mode));included.append(path)
    include(ROOT/'README.md','front');body.append(r'\mainmatter')
    for folder in PARTS:
        title=folder.name.split('-',1)[1]
        body.append(r'\part{'+tex(title)+'}')
        guide=folder/'README.md'
        if guide.exists():include(guide,'guide')
        for path in sorted(folder.glob('[0-9][0-9]-*.md')):include(path)
    body.append(r'\appendix\part{学习附录、练习与完整附件}')
    for path in sorted(ROOT.glob('附录/**/*.md')):include(path)
    body.append(r'\chapter{章节练习与产出验收}')
    include(ROOT/'assets/practice/README.md','attachment')
    for path in sorted(ROOT.glob('assets/practice/part*.md')):include(path,'attachment')
    body.append(r'\chapter{完整规则、技能与工程附件}')
    for path in sorted(ROOT.glob('assets/**/*.md')):
        if path not in included:include(path,'attachment')
    for path in sorted(ROOT.glob('data/**/*.md')):include(path,'attachment')
    assert set(included)==set(DOCS) and len(included)==len(DOCS)
    body.append(r'\end{document}')
    source='\n\n'.join(body)
    # The anchor belongs to the heading; remove the earlier duplicate labels.
    seen=set();lines=[]
    for line in source.splitlines():
        if re.fullmatch(r'\s*\\label\{doc-[a-f0-9]+\}',line):
            if line not in seen:seen.add(line);lines.append(line)
        else:lines.append(line)
    (OUT/'course-complete.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    manifest={'documents':len(included),'chapters':sum(len(list(d.glob('[0-9][0-9]-*.md'))) for d in PARTS),**COUNTS,'unique_images':len(IMAGES),
              'sources':{p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in included},
              'images':{p.relative_to(ROOT).as_posix():v for p,v in IMAGES.items()},
              'scope':'Complete Markdown documents; external source code/data/JSON links retained as repository links.'}
    (OUT/'build-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('sources','images')},ensure_ascii=False))
    if args.compile:
        executable=shutil.which('xelatex')
        if not executable:raise RuntimeError('XeLaTeX not found on PATH')
        build=ROOT/'tmp/pdfs';build.mkdir(parents=True,exist_ok=True)
        for n in range(1,4):
            with (build/f'compile-{n}.log').open('w',encoding='utf-8') as log:
                result=subprocess.run([executable,'-interaction=nonstopmode','-halt-on-error',
                                       '-output-directory='+build.as_posix(),'course-complete.tex'],
                                      cwd=OUT,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:raise RuntimeError(f'XeLaTeX failed; see {build / f"compile-{n}.log"}')
            print(f'XeLaTeX pass {n}/3 completed',flush=True)
        shutil.copy2(build/'course-complete.pdf',OUT/'course-complete.pdf')


if __name__=='__main__':main()
