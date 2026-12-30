from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json, sys, traceback
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine import Engine, COLS

LABELS = ['تأمین مالی','برونداد پژوهشی','مجلات چارک اول','همکاری بین‌المللی','مقالات پراستناد','مقالات داغ','استنادهای پنج‌ساله','شاخص H پنج‌ساله','اختراع‌ها','طرح‌های اثرگذار']
E = Engine()
class Handler(BaseHTTPRequestHandler):
    def respond(self, obj, status=200):
        raw=json.dumps(obj,ensure_ascii=False).encode()
        self.send_response(status); self.send_header('Content-Type','application/json; charset=utf-8'); self.send_header('Content-Length',str(len(raw))); self.send_header('Access-Control-Allow-Origin','*'); self.end_headers(); self.wfile.write(raw)
    def do_GET(self):
        if self.path == '/api/meta':
            base=E.evaluate([0]*10)
            self.respond({'baseline':base,'indicators':[{'key':k,'label':v,'baseline':float(E.base[i]),'headroom95':float(E.headroom(.95)[i])} for i,(k,v) in enumerate(zip(COLS,LABELS))], 'reference_n':180,'center_rank':41,'scores':[float(v) for v in E.y], 'mean':float(E.y.mean()),'sd':float(E.y.std()),'median':float(__import__('numpy').median(E.y)),'min_score':float(E.y.min()),'max_score':float(E.y.max())})
        elif self.path in ('/','/index.html'):
            data=(Path(__file__).parent/'index.html').read_bytes(); self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
        else: self.send_error(404)
    def do_POST(self):
        if self.path != '/api/run': return self.send_error(404)
        try:
            obj=json.loads(self.rfile.read(int(self.headers.get('Content-Length','0'))))
            growths=[float(x.strip())/100 for x in obj.get('growth','0').split(',') if x.strip()]
            if not growths: growths=[0.0]
            mode=obj.get('mode')
            if mode=='manual':
                delta=[float(x) for x in obj.get('delta',[])]
                out={'kind':'manual','scenario':[dict(growth=g,**E.evaluate(delta,g)) for g in growths], 'delta':dict(zip(COLS,delta))}
            else:
                kind=mode; value=float(obj['target']); q=float(obj.get('q',95))/100
                locked=[COLS[int(i)] for i in obj.get('locked',[])]
                out=E.optimize(kind,value,headroom=E.headroom(q),locked=locked,growths=growths,objective=obj.get('objective','balanced'))
                out['kind']='optimization'; out['target']={'kind':kind,'value':value}; out['q']=q
                out['headroom_used']=dict(zip(COLS, map(float,E.headroom(q))))
            self.respond({'ok':True,'result':out,'indicators':LABELS})
        except Exception as e:
            self.respond({'ok':False,'error':str(e)},400)
    def log_message(self,*args): pass
if __name__=='__main__':
    print('RSO-CMERC local app: http://127.0.0.1:8765')
    ThreadingHTTPServer(('127.0.0.1',8765),Handler).serve_forever()
