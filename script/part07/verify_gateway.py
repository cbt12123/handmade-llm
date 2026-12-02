"""Check the public text contract against a live backend, including failure cases."""
import argparse,subprocess,sys,time,json
import requests,numpy as np
from common import save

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
        save('gateway-validation-'+args.route+'.json',{'route':args.route,'invalid_cases_passed':len(invalid)+2,
             'shape':list(vectors.shape),'max_norm_error':norm,'elapsed_ms':data['elapsed_ms']})
        print(args.route,'gateway validation passed',flush=True)
    finally:
        process.terminate()
        try:process.communicate(timeout=10)
        except subprocess.TimeoutExpired:process.kill();process.communicate()

if __name__=='__main__':main()
