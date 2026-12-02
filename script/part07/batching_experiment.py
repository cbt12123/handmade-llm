"""Measure same-length concurrent requests and server execution counters."""
import argparse,time,concurrent.futures
import requests,numpy as np
from common import encode_inputs,save,TEXTS,NAMES,OUT,compare,require_parity
from check_services import infer

p=argparse.ArgumentParser();p.add_argument('--label',required=True);args=p.parse_args()
url='http://127.0.0.1:18500/v2/models/bge_fp16/stats'
def stats():
    r=requests.get(url,timeout=10);r.raise_for_status();s=r.json()['model_stats'][0]
    return {k:int(s[k]) for k in ['inference_count','execution_count']}
feed=encode_inputs(['如何优化GPU模型部署？'],128)
for _ in range(5):infer('bge_fp16',feed)
before=stats()
def one(_):
    start=time.perf_counter();infer('bge_fp16',feed);return (time.perf_counter()-start)*1000
start=time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:times=list(pool.map(one,range(64)))
elapsed=time.perf_counter()-start;after=stats()
delta={k:after[k]-before[k] for k in before}
# Distinct texts catch response-routing/order bugs that identical performance requests cannot.
# Do this AFTER the timing/counter window, so quality calls do not contaminate batching metrics.
mixed=encode_inputs(TEXTS,128)
def check_one(i):return infer('bge_fp16',{k:mixed[k][i:i+1] for k in NAMES})[0]
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    vectors=np.stack(list(pool.map(check_one,range(len(TEXTS)))))
reference=np.load(OUT/'build/reference.npz')['embeddings']
quality=compare(reference,vectors);require_parity(quality)
report={'label':args.label,'requests':64,'concurrency':8,'batch':1,'sequence':128,
        'elapsed_seconds':elapsed,'texts_per_second':64/elapsed,'p50_ms':float(np.median(times)),
        'p95_ms':float(np.percentile(times,95)),'milliseconds':times,'server_counter_delta':delta,
        'effective_batch':delta['inference_count']/delta['execution_count'],
        'mixed_request_quality':quality,'mixed_requests_passed':len(TEXTS)}
save('batching-'+args.label+'.json',report);print(report,flush=True)
