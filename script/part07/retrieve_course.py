"""Build a small index from real course Markdown; report sources, not generated answers."""
import argparse,re,time,json,hashlib
import numpy as np
from common import ROOT,OUT,INSTRUCTION,encode_inputs,save
from check_services import infer

def main():
    p=argparse.ArgumentParser();p.add_argument('--route',default='bge_fp16')
    p.add_argument('--query',default='生成时为什么要使用KV缓存？');args=p.parse_args()
    chunks=[];sources={}
    # Deliberately bounded teaching corpus; not the entire book.
    for number in ['01','09','13','16','29']:
        source=next(ROOT.glob('第*部分*/'+number+'-*.md'))
        sources[source.relative_to(ROOT).as_posix()]=hashlib.sha256(source.read_bytes()).hexdigest()
        text=source.read_text(encoding='utf-8')
        text=re.sub(r'```.*?```','',text,flags=re.S)
        for block in re.split(r'\n\s*\n',text):
            block=block.strip()
            if len(block)<80:continue
            for start in range(0,len(block),400):
                fragment=block[start:start+500]
                if len(fragment)>=80:
                    chunks.append({'source':source.relative_to(ROOT).as_posix(),'text':fragment})
    vectors=[]
    for start in range(0,len(chunks),8):
        feed=encode_inputs([c['text'] for c in chunks[start:start+8]],512)
        vectors.append(infer(args.route,feed))
    matrix=np.concatenate(vectors)
    index_meta={'model':'BAAI/bge-base-zh-v1.5','revision':'f03589ceff5aac7111bd60cfc7d497ca17ecac65',
                'pooling':'CLS','normalize':True,'max_tokens':512,'route':args.route,
                'sources_sha256':sources,'chunks':chunks}
    np.savez(OUT/'build/course-index.npz',embeddings=matrix)
    (OUT/'build/course-index.json').write_text(json.dumps(index_meta,ensure_ascii=False,indent=2),encoding='utf-8')
    query=infer(args.route,encode_inputs([INSTRUCTION+args.query],128))[0]
    scores=matrix@query;order=np.argsort(-scores)[:3]
    report={'route':args.route,'query':args.query,'chunks':len(chunks),
            'model':index_meta['model'],'revision':index_meta['revision'],'index_rebuilt':True,
            'pooling':'CLS','normalize':True,'sources_sha256':sources,
            'scope':'chapters 01,09,13,16,29; paragraph chunks, max 500 chars, 100-char overlap',
            'top3':[{'score':float(scores[i]),**chunks[i]} for i in order]}
    save('course-retrieval.json',report)
    print(report,flush=True)

if __name__=='__main__':main()
