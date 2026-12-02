"""Check the public text contract against a live backend, including failure cases."""
import argparse,subprocess,sys,time,json
import requests,numpy as np
from common import save, encode_inputs, compare, require_parity
from check_services import infer

def main():
    p=argparse.ArgumentParser();p.add_argument('--route',default='bge_fp16');args=p.parse_args()
    port=18513;url=f'http://127.0.0.1:{port}/embed'
    process=subprocess.Popen([sys.executable,str(__import__('pathlib').Path(__file__).with_name('gateway.py')),
                              '--route',args.route,'--port',str(port)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        for _ in range(120):
            if process.poll() is not None:raise RuntimeError(process.stderr.read().decode())
            try:
                if requests.post(url,json={'texts':[]},timeout=1).status_code==400:break
            except requests.ConnectionError:pass
            time.sleep(.25)
        else:raise RuntimeError('gateway startup timeout')
        invalid=[[],None,'hello',{'texts':[]},{'texts':[' ']},{'texts':'abc'},{'texts':['x']*33},
                 {'texts':['x'],'kind':'unknown'}]
        for payload in invalid:
            r=requests.post(url,data=json.dumps(payload),headers={'Content-Type':'application/json'},timeout=10)
            assert r.status_code==400,(payload,r.text)
        r=requests.post(url,data=b'{',timeout=10);assert r.status_code==400
        r=requests.post(url,data=b'x'*(1024*1024+1),timeout=10);assert r.status_code==400
        r=requests.post(url,json={'texts':['如何理解KV缓存？','怎么遍历Python列表？'],'kind':'query'},timeout=60)
        r.raise_for_status();data=r.json();vectors=np.asarray(data['embeddings'])
        assert vectors.shape==(2,768) and np.isfinite(vectors).all()
        norm=float(np.max(np.abs(np.linalg.norm(vectors,axis=1)-1)));assert norm<0.001
        mixed=['短文本', '模型部署与向量检索精度检查。'*5, '保留文档来源和有效token。'*25]
        r=requests.post(url,json={'texts':mixed,'kind':'passage'},timeout=60)
        r.raise_for_status(); optimized=r.json()
        assert optimized['padding_policy']=='buckets'
        # Independent fixed512 backend call catches token changes and wrong row restoration.
        parity=compare(infer(args.route,encode_inputs(mixed,512)),np.asarray(optimized['embeddings']))
        require_parity(parity)
        save('gateway-validation-'+args.route+'.json',{'route':args.route,'invalid_cases_passed':len(invalid)+2,
             'shape':list(vectors.shape),'max_norm_error':norm,'elapsed_ms':data['elapsed_ms'],
             'padding_policy':'buckets','mixed_bucket_row_order_parity':parity})
        print(args.route,'gateway validation passed',flush=True)
    finally:
        process.terminate()
        try:process.communicate(timeout=10)
        except subprocess.TimeoutExpired:process.kill();process.communicate()

if __name__=='__main__':main()
