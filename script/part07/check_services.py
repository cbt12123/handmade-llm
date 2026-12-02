"""Actual HTTP output checks and serial-request timings; run in dev container --network host."""
import argparse,time,concurrent.futures
import numpy as np
import requests
from common import NAMES,OUT,TEXTS,encode_inputs,compare,save,retrieval,require_parity

def infer(route,feed):
    if route=='tf':
        payload={'signature_name':'serving_default','inputs':{k:feed[k].astype('int32').tolist() for k in NAMES}}
        r=requests.post('http://127.0.0.1:18501/v1/models/bge:predict',json=payload,timeout=60)
        if not r.ok:raise RuntimeError(f'TF Serving HTTP {r.status_code}: {r.text[:2000]}')
        v=r.json()['outputs']
        if isinstance(v,dict):v=v['embeddings']
    else:
        payload={'inputs':[{'name':k,'shape':list(feed[k].shape),'datatype':'INT64','data':feed[k].ravel().tolist()} for k in NAMES],
                 'outputs':[{'name':'embeddings'}]}
        r=requests.post('http://127.0.0.1:18500/v2/models/'+route+'/infer',json=payload,timeout=60)
        if not r.ok:raise RuntimeError(f'Triton HTTP {r.status_code}: {r.text[:2000]}')
        v=r.json()['outputs'][0];v=np.asarray(v['data']).reshape(v['shape'])
    return np.asarray(v,dtype=np.float32)

def main():
    p=argparse.ArgumentParser();p.add_argument('--routes',nargs='+',default=['bge_fp32','bge_fp16','tf']);args=p.parse_args()
    ref=np.load(OUT/'build/reference.npz');report={}
    for route in args.routes:
        actual=infer(route,{k:ref[k] for k in NAMES});metric=compare(ref['embeddings'],actual)
        require_parity(metric)
        checks=[]
        for batch,length in [(1,8),(2,32),(4,128),(1,512)]:
            case=np.load(OUT/f'build/case-{batch}-{length}.npz')
            feed={k:case[k] for k in NAMES}
            result=infer(route,feed)
            assert result.shape==(batch,768) and np.isfinite(result).all()
            parity=compare(case['embeddings'],result)
            require_parity(parity)
            checks.append({'batch':batch,'length':length,'shape':list(result.shape),**parity})
        # Same text with more masked padding should keep its embedding.
        a=infer(route,encode_inputs(['你好，向量检索'],32))
        b=infer(route,encode_inputs(['你好，向量检索'],128))
        padding=compare(a,b);require_parity(padding)
        samples=[]
        for batch,length in [(1,32),(8,128),(1,512)]:
            feed=encode_inputs(['GPU部署和模型性能优化']*batch,length)
            for _ in range(5):infer(route,feed)
            times=[]
            for _ in range(30):
                start=time.perf_counter();infer(route,feed);times.append((time.perf_counter()-start)*1000)
            samples.append({'batch':batch,'length':length,'milliseconds':times,
                            'p50_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95)),
                            'texts_per_second':batch/(np.mean(times)/1000)})
        report[route]={'parity':metric,'retrieval':retrieval(actual),'shape_checks':checks,
                       'padding_invariance':padding,'serial_http':samples}
        print(route,report[route],flush=True)
        save('service-validation.json',report)

if __name__=='__main__':main()
