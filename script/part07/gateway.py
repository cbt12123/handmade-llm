"""Optional local text API, same request contract for either model server."""
import argparse,json,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from common import INSTRUCTION,encode_inputs
from check_services import infer
from padding import plan_batches, restore_vectors

def main():
    p=argparse.ArgumentParser();p.add_argument('--route',choices=['tf','bge_fp32','bge_fp16'],default='bge_fp16')
    p.add_argument('--port',type=int,default=18503)
    p.add_argument('--padding-policy',choices=['fixed512','buckets'],default='buckets');args=p.parse_args()
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,data):
            body=json.dumps(data,ensure_ascii=False).encode()
            self.send_response(status);self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def do_POST(self):
            if self.path!='/embed':return self.reply(404,{'error':'use POST /embed'})
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=1024*1024:raise ValueError('body must be 1..1048576 bytes')
                data=json.loads(self.rfile.read(n))
                if not isinstance(data,dict):raise ValueError('JSON body must be an object')
                texts=data.get('texts');kind=data.get('kind','passage')
                if not isinstance(texts,list) or not 1<=len(texts)<=32:raise ValueError('texts: 1..32 strings')
                if any(not isinstance(t,str) or not t.strip() for t in texts):raise ValueError('empty text is not accepted')
                if kind not in ['query','passage']:raise ValueError('kind must be query or passage')
                if kind=='query':texts=[INSTRUCTION+t for t in texts]
                start=time.perf_counter()
                # Canonical truncation happens once; bucketing only removes masked padding.
                feed=encode_inputs(texts,512)
                jobs=plan_batches(feed,args.padding_policy)
                vectors=restore_vectors([(ids,infer(args.route,x)) for ids,x in jobs],len(texts))
                self.reply(200,{'model':'BAAI/bge-base-zh-v1.5','route':args.route,
                                'embeddings':vectors.tolist(),'elapsed_ms':(time.perf_counter()-start)*1000,
                                'max_tokens':512,'truncation':True,'padding_policy':args.padding_policy})
            except (ValueError,TypeError,json.JSONDecodeError) as e:self.reply(400,{'error':str(e)})
            except Exception:self.reply(502,{'error':'embedding backend failed'})
    print(f'Local text gateway http://127.0.0.1:{args.port}/embed route={args.route}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()

if __name__=='__main__':main()
