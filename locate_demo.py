from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(ROOT / '.hf-cache'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
sys.path.insert(0, str(ROOT / 'Embodied'))

import torch
from PIL import Image, ImageDraw, ImageOps
from transformers import AutoModel, AutoProcessor, AutoTokenizer, BitsAndBytesConfig
from locateanything_worker import LocateAnythingWorker


class LocalWorker(LocateAnythingWorker):
    def __init__(self, mode='4bit'):
        path = str(ROOT / 'models' / 'LocateAnything-3B')
        self.device = 'cuda' if mode != 'cpu' else 'cpu'
        self.dtype = torch.bfloat16 if self.device == 'cuda' else torch.float32
        self.use_batch_runtime = False
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, local_files_only=True)
        options = dict(trust_remote_code=True, local_files_only=True, torch_dtype=self.dtype,
                       attn_implementation='sdpa', low_cpu_mem_usage=True)
        if mode == '4bit':
            options['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=self.dtype,
                llm_int8_skip_modules=['vision_model', 'mlp1', 'lm_head'])
            options['device_map'] = {'': 0}
        elif mode == 'offload':
            options['device_map'] = 'auto'
            options['max_memory'] = {0: '5GiB', 'cpu': '24GiB'}
        else:
            options['device_map'] = {'': self.device}
        self.model = AutoModel.from_pretrained(path, **options).eval()


def detect(worker, source, categories, max_side=448, max_tokens=128):
    image = ImageOps.exif_transpose(source).convert('RGB')
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = worker.detect(image, categories, max_new_tokens=max_tokens, generation_mode='hybrid', verbose=False)
    if worker.device == 'cuda':
        torch.cuda.synchronize()
    answer = str(result['answer'])
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    boxes = []
    for match in re.finditer(r'<box><(\d+)><(\d+)><(\d+)><(\d+)></box>', answer):
        coords = list(map(int, match.groups()))
        x1, y1, x2, y2 = [max(0, min(1000, x)) for x in coords]
        rect = (x1*image.width/1000, y1*image.height/1000,
                x2*image.width/1000, y2*image.height/1000)
        if rect[0] <= rect[2] and rect[1] <= rect[3]:
            draw.rectangle(rect, outline='#22ff66', width=3)
            boxes.append(coords)
    stats = {'answer': answer, 'boxes': boxes, 'seconds': round(time.perf_counter()-start, 2),
             'size': list(image.size)}
    if worker.device == 'cuda':
        stats['peak_gpu_mib'] = round(torch.cuda.max_memory_allocated()/2**20)
        stats['peak_reserved_mib'] = round(torch.cuda.max_memory_reserved()/2**20)
        # Preserve model weights but release unused request buffers for Eagle.
        torch.cuda.empty_cache()
    return annotated, stats


HTML = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>LocateAnything 本地 Demo</title><style>
body{font:16px system-ui;background:#10151d;color:#edf3fb;max-width:860px;margin:40px auto;padding:0 20px}section{background:#1a2330;padding:24px;border-radius:16px}label{display:block;margin:14px 0 6px}input,button{font:inherit;padding:10px;border-radius:8px;border:1px solid #536078;color:inherit;background:#263244}input[type=text]{box-sizing:border-box;width:100%}button{margin:16px 0;background:#23871c;cursor:pointer}button:disabled{opacity:.6}img{max-width:100%;display:block}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>
<h1>LocateAnything · 本地目标检测</h1><p>选择图片，输入英文目标名称；多个类别以逗号分隔。</p><section><label>图片</label><input id="file" type="file" accept="image/*"><label>目标类别</label><input id="query" type="text" value="dog"><button id="go">检测</button><p id="status" role="status"></p><img id="result"><pre id="output"></pre></section>
<script>const $=x=>document.getElementById(x);$('go').onclick=async()=>{const f=$('file').files[0];if(!f){$('status').textContent='请选择图片';return}if(f.size>12*1024*1024){$('status').textContent='请选择小于12MB的图片';return}$('go').disabled=true;$('status').textContent='正在检测…';try{const data=await new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(r.result.split(',')[1]);r.onerror=reject;r.readAsDataURL(f)});const r=await fetch('/detect',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:data,query:$('query').value})});const j=await r.json();if(!r.ok)throw Error(j.error);$('result').src='data:image/png;base64,'+j.image;delete j.image;$('output').textContent=JSON.stringify(j,null,2);$('status').textContent='检测完成'}catch(e){$('status').textContent='错误：'+e.message}finally{$('go').disabled=false}};</script></html>'''


def serve(worker, port):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, content, mime):
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path == '/':
                self.reply(200, HTML.encode(), 'text/html; charset=utf-8')
            elif self.path == '/health':
                self.reply(200, b'{"ready":true,"model":"LocateAnything-3B"}', 'application/json')
            else:
                self.reply(404, b'Not found', 'text/plain')

        def do_POST(self):
            if self.path != '/detect':
                self.reply(404, b'Not found', 'text/plain')
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 17*1024*1024:
                    raise ValueError('Image upload is too large')
                data = json.loads(self.rfile.read(length))
                categories = [c.strip() for c in data['query'].split(',') if c.strip()][:8]
                if not categories or any(len(c) > 100 for c in categories):
                    raise ValueError('Enter one or more valid categories')
                raw = base64.b64decode(data['image'], validate=True)
                with Image.open(io.BytesIO(raw)) as img:
                    if img.width*img.height > 40_000_000:
                        raise ValueError('Image dimensions are too large')
                    max_side=max(448,min(1280,int(data.get('max_side',448))))
                    max_tokens=max(32,min(256,int(data.get('max_tokens',128))))
                    annotated, result = detect(worker, img, categories,max_side,max_tokens)
                buf = io.BytesIO()
                annotated.save(buf, format='PNG')
                result['image'] = base64.b64encode(buf.getvalue()).decode('ascii')
                self.reply(200, json.dumps(result, ensure_ascii=False).encode(), 'application/json')
            except Exception as e:
                self.reply(400, json.dumps({'error': str(e)}).encode(), 'application/json')

    print(f'Local demo: http://127.0.0.1:{port}', flush=True)
    HTTPServer(('127.0.0.1', port), Handler).serve_forever()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--image', type=Path)
    p.add_argument('--query', default='dog')
    p.add_argument('--output', type=Path, default=ROOT / 'test_result.png')
    p.add_argument('--mode', choices=['4bit', 'offload', 'cpu'], default='4bit')
    p.add_argument('--port', type=int, default=7860)
    p.add_argument('--max-side', type=int, default=448)
    p.add_argument('--max-tokens', type=int, default=128)
    args = p.parse_args()
    print('Loading model:', args.mode, flush=True)
    worker = LocalWorker(args.mode)
    if args.image:
        with Image.open(args.image) as img:
            annotated, result = detect(worker, img, args.query.split(','), args.max_side, args.max_tokens)
        annotated.save(args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    else:
        serve(worker, args.port)


if __name__ == '__main__':
    main()
