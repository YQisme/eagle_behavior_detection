"""Local RTSP behavior review with optional LocateAnything grounding."""
import collections
import base64
import gc
import json
import os
import re
import subprocess
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
from urllib.request import Request, urlopen
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS','rtsp_transport;tcp')
os.environ.setdefault('OPENCV_FFMPEG_LOGLEVEL','-8')
os.environ.setdefault('OPENCV_LOG_LEVEL','OFF')
import cv2
import numpy as np
import torch
from PIL import Image
from eagle2_small import EagleSmall
from eagle_history import EventHistory

URL=os.environ.get('LOCATE_RTSP_URL')
if not URL: raise SystemExit('Missing camera URL')
PORT=7861
history=EventHistory(Path(__file__).resolve().parent/'history')
BUILTIN_MODES={
    'general':('综合异常','an obvious fall or collapse, a person lying on the floor, or visibly struggling to rise from the floor'),
    'fall':('跌倒','a visible transition from upright to falling or collapsing onto the floor'),
    'lying':('躺地','a person visibly lying horizontally on the floor, not on furniture'),
    'slumped':('异常蜷缩','a person clearly slumped or curled up low on the floor'),
    'floor_sitting':('坐在地上','a person sitting directly on the floor or ground, not on a chair or other furniture'),
}
CUSTOM_MODE_FILE=Path(__file__).resolve().parent/'custom_modes.json'


def load_custom_modes():
    try:
        data=json.loads(CUSTOM_MODE_FILE.read_text(encoding='utf-8'))
        return {k:v for k,v in data.items() if re.fullmatch(r'custom_[a-f0-9]{12}',k) and isinstance(v,dict)
                and isinstance(v.get('label'),str) and 0<len(v['label'])<=30 and isinstance(v.get('description'),str)
                and 0<len(v['description'])<=300}
    except (OSError,ValueError,AttributeError):return {}


custom_modes=load_custom_modes()
MODES=dict(BUILTIN_MODES)
MODES.update({k:(v['label'],v['description']) for k,v in custom_modes.items()})


def save_custom_modes(data):
    tmp=CUSTOM_MODE_FILE.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,CUSTOM_MODE_FILE)


def comprehensive_rules():
    items='\n'.join(f'- {label}: {description}' for key,(label,description) in MODES.items() if key!='general')
    return ('\n\nComprehensive mode must check EVERY configured event below, in addition to obvious difficulty rising from the floor. '
            'PRESENT if any one defined event is visibly present; inclusion does not depend on whether the event is normally considered abnormal. '
            'If PRESENT, name the matching event type and give observable evidence.\n'+items)


PROMPT_FILE=Path(__file__).resolve().parent/'prompt_overrides.json'
OUTPUT_RULES=('Do not infer identity, intent, or medical status. The first line must be exactly PRESENT, ABSENT, or UNCERTAIN. '
              'PRESENT means the specified event is clearly visible, ABSENT means it is not visible, and UNCERTAIN means the evidence is insufficient. '
              'On the second line give one short observable reason in Chinese, consistent with the first line.')


def default_prompt(key):
    action='any configured event in the comprehensive list below' if key=='general' else MODES[key][1]
    return (f'Watch this chronological camera clip. Check ONLY whether the following specified event is visibly present: {action}. '
            'This is an event-presence detection task, not a judgement of whether behaviour is normal or abnormal. '
            'If at least one instance of the specified event is clearly visible, output PRESENT even if the behaviour is ordinary, intentional, harmless, or socially acceptable. '
            'Output ABSENT only if no instance of the specified event is visible and the scene can be assessed. '
            'Output UNCERTAIN when occlusion, distance, or missing motion evidence prevents a reliable decision. '
            'For a fall, require a visible transition; lying down alone is insufficient. For a sitting-on-floor query, visible sitting directly on the floor is PRESENT.')


def load_prompts():
    try:
        data=json.loads(PROMPT_FILE.read_text(encoding='utf-8'))
        return {k:v for k,v in data.items() if (k in MODES or k.removesuffix(':image') in MODES) and isinstance(v,str) and 0<len(v)<=6000}
    except (OSError,ValueError,AttributeError): return {}


prompt_overrides=load_prompts()


def resolve_input(key,choice):
    if choice!='auto':return choice
    return 'image' if MODES[key][0] in {'喝水','抽烟','吃东西','坐姿','躺地','坐在地上','异常蜷缩'} else 'video'


def prompt_info(key,kind=None):
    kind=kind or resolve_input(key,input_choice)
    if kind=='image':
        if MODES[key][0]=='喝水':default='In this still image, is anyone holding a cup or mug directly against their mouth in a drinking posture? Answer YES or NO first, then describe the visible evidence. Do not require motion.'
        else:default=f'In this still image, is the following specified visible posture or event present: {MODES[key][1]}? Do not require motion or infer intent.'
        storekey=key+':image';body=prompt_overrides.get(storekey,default)
        rules='Answer YES if the specified visual evidence is visible, NO if it is absent, or UNKNOWN if it cannot be assessed. Do not infer identity or medical status. Give a brief visible reason.'
        if key=='general':rules+=comprehensive_rules()
        return {'mode':key,'kind':kind,'body':body,'default':default,'rules':rules,'full':body+'\n\n'+rules,'custom':storekey in prompt_overrides}
    body=prompt_overrides.get(key,default_prompt(key))
    rules=OUTPUT_RULES+(comprehensive_rules() if key=='general' else '')
    return {'mode':key,'kind':kind,'body':body,'default':default_prompt(key),'rules':rules,
            'full':body+'\n\n'+rules,'custom':key in prompt_overrides}


def save_prompts(data):
    tmp=PROMPT_FILE.with_suffix('.tmp'); tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8'); os.replace(tmp,PROMPT_FILE)


SAMPLE_FPS=2.0
RESOLUTION_PROFILES={448:1,896:2,1280:4,1920:6}
TILE_OPTIONS=(1,2,4,6,8,12)
MODEL_OPTIONS={'2b':'Eagle2-2B'}
INPUT_OPTIONS={'auto':'自动（按动作选择）','image':'单帧图片','video':'多帧视频'}

def location_prompt(key):
    def description(k):
        if MODES[k][0]=='喝水':return 'person drinking from a cup or mug held against their mouth'
        return 'person visibly performing this action: '+MODES[k][1].replace(',', ';')
    return ','.join(description(k) for k in MODES if k!='general') if key=='general' else description(key)


def parse_location(raw):
    items=[list(map(int,m.groups())) for m in re.finditer(r'<box><(\d+)><(\d+)><(\d+)><(\d+)></box>',raw)]
    if not isinstance(items,list):return []
    out=[]
    for b in items[:12]:
        if not isinstance(b,list) or len(b)!=4 or not all(type(x) is int and 0<=x<=1000 for x in b):continue
        x1,y1,x2,y2=b
        if x2-x1<10 or y2-y1<10 or (x2-x1)*(y2-y1)>800000:continue
        out.append(b)
    return out

LOCATE_API='http://127.0.0.1:7865'
locate_process=None
inference_lock=threading.Lock()
evidence_lock=threading.Lock()

def ensure_locate_service():
    global locate_process
    def ready():
        try:
            with urlopen(LOCATE_API+'/health',timeout=2) as response:return json.load(response).get('model')=='LocateAnything-3B'
        except Exception:return False
    if ready():return
    if locate_process is None or locate_process.poll() is not None:
        root=Path(__file__).resolve().parent
        env=dict(os.environ,PYTHONIOENCODING='utf-8');env.pop('LOCATE_RTSP_URL',None)
        cmd=[str(root/'.venv'/'Scripts'/'python.exe'),str(root/'locate_demo.py'),'--port','7865','--mode','4bit']
        with (root/'locate-resident.stdout.log').open('ab') as out,(root/'locate-resident.stderr.log').open('ab') as err:
            locate_process=subprocess.Popen(cmd,cwd=str(root),env=env,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    for _ in range(90):
        if ready():return
        if locate_process.poll() is not None:break
        time.sleep(1)
    raise RuntimeError('LocateAnything resident service not ready')

def locate_anything(frame,query,max_side):
    ensure_locate_service()
    ok,encoded=cv2.imencode('.png',frame)
    if not ok:raise RuntimeError('Cannot encode frame')
    payload=json.dumps({'image':base64.b64encode(encoded).decode('ascii'),'query':query,
                        'max_side':min(1280,max(896,max_side)),'max_tokens':256}).encode('utf-8')
    with urlopen(Request(LOCATE_API+'/detect',data=payload,headers={'Content-Type':'application/json'}),timeout=180) as response:
        data=json.load(response)
    return str(data['answer']),parse_location(str(data['answer']))

def locate_history_frame(event,segment,index):
    item=history.evidence_frame(event,segment,index)
    if item is None:return None
    record,_,source=item
    with lock:
        key=record.get('mode');label=record.get('label','')
        query=record.get('location_query') or (location_prompt(key) if key in MODES else 'person visibly performing: '+label)
    frame=cv2.imdecode(np.frombuffer(source,dtype=np.uint8),cv2.IMREAD_COLOR)
    if frame is None:raise RuntimeError('Evidence image unreadable')
    with evidence_lock:
        result=history.location_cache(event,segment,index,query)
        cached=result is not None
        if not cached:
            with inference_lock:
                torch.cuda.empty_cache()
                raw,boxes=locate_anything(frame,query,1280)
            result={'answer':raw,'boxes':boxes}
            history.location_cache(event,segment,index,query,result)
    boxes=parse_location(result['answer'])
    h,w=frame.shape[:2]
    for i,(x1,y1,x2,y2) in enumerate(boxes,1):
        p1=(round(x1*w/1000),round(y1*h/1000));p2=(round(x2*w/1000),round(y2*h/1000))
        cv2.rectangle(frame,p1,p2,(0,0,255),max(2,w//450));cv2.putText(frame,f'Candidate {i}',(p1[0],max(20,p1[1]-5)),cv2.FONT_HERSHEY_SIMPLEX,.75,(0,0,255),2)
    return {'boxes':boxes,'answer':result['answer'],'cached':cached,'frame':index,'image':base64.b64encode(jpeg(frame)).decode('ascii')}
REGIONS={'full':('全画面',(0,0,1,1))}
SETTINGS_FILE=Path(__file__).resolve().parent/'video_settings.json'


def load_settings():
    try:
        data=json.loads(SETTINGS_FILE.read_text(encoding='utf-8'));value=int(data.get('resolution',896));tiles=int(data.get('max_tiles',RESOLUTION_PROFILES.get(value,2)));win=int(data.get('window',16));region=data.get('region','full')
        model=data.get('model_choice','2b');inp=data.get('input_choice','auto');loc=data.get('location_enabled',False)
        return (value if value in RESOLUTION_PROFILES else 896,tiles if tiles in TILE_OPTIONS else 2,win if win in (4,8,16) else 16,region if region in REGIONS else 'full',model if model in MODEL_OPTIONS else '2b',inp if inp in INPUT_OPTIONS else 'auto',False)
    except (OSError,ValueError,TypeError,AttributeError):return 896,2,16,'full','2b','auto',False


def save_settings(value,tiles,win,region,model,inp,loc):
    tmp=SETTINGS_FILE.with_suffix('.tmp');tmp.write_text(json.dumps({'resolution':value,'max_tiles':tiles,'window':win,'region':region,'model_choice':model,'input_choice':inp,'location_enabled':loc}),encoding='utf-8');os.replace(tmp,SETTINGS_FILE)


lock=threading.Condition(); samples=collections.deque(maxlen=20)
seq=0; latest=None; live=None; live_no=0; clip_image=None; review_no=0; mode='general'; version=0
resolution,max_tiles,window,region,model_choice,input_choice,location_enabled=load_settings()
state={'camera':'connecting','model':'loading','mode':mode,'label':MODES[mode][0],'result':None,'camera_frames':0,'reviews':0,
       'window':window,'sample_fps':SAMPLE_FPS,'resolution':resolution,'max_tiles':max_tiles,'region':region,'model_choice':model_choice,'input_choice':input_choice,'location_enabled':location_enabled}


def update(**kw):
    with lock: state.update(kw); lock.notify_all()


def jpeg(frame,max_side=1280):
    h,w=frame.shape[:2]; ratio=min(1.,max_side/max(w,h))
    if ratio<1: frame=cv2.resize(frame,(round(w*ratio),round(h*ratio)),interpolation=cv2.INTER_AREA)
    ok,buf=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,85])
    if not ok: raise RuntimeError('JPEG encoding failed')
    return buf.tobytes()


def montage(frames):
    cells=[]
    for i,frame in enumerate(frames):
        cell=cv2.resize(frame,(320,180),interpolation=cv2.INTER_AREA)
        cv2.putText(cell,f'{i/SAMPLE_FPS:.1f}s',(10,24),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,220,255),2)
        cells.append(cell)
    while len(cells)%4: cells.append(np.zeros_like(cells[0]))
    return jpeg(np.vstack([np.hstack(cells[i:i+4]) for i in range(0,len(cells),4)]))


def capture():
    global seq,latest,live,live_no
    while True:
        cap=None
        try:
            cap=cv2.VideoCapture(URL,cv2.CAP_FFMPEG,[cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,7000,cv2.CAP_PROP_READ_TIMEOUT_MSEC,7000])
            if not cap.isOpened(): raise RuntimeError('camera open')
            with lock: samples.clear(); state.update(camera='connected')
            last_sample=last_preview=0.
            while True:
                ok,frame=cap.read()
                if not ok: raise RuntimeError('camera read')
                now=time.monotonic(); preview=None
                if now-last_preview>=.12: preview=jpeg(frame); last_preview=now
                with lock:
                    seq+=1; latest=frame; state['camera_frames']=seq
                    if now-last_sample>=1/SAMPLE_FPS: samples.append((now,seq,frame)); last_sample=now
                    if preview is not None: live=preview; live_no+=1
                    lock.notify_all()
        except Exception:
            with lock: samples.clear(); state.update(camera='reconnecting'); lock.notify_all()
        finally:
            if cap is not None: cap.release()
        time.sleep(2)


def analyze():
    global clip_image,review_no
    model=None; loaded_key=None; previous=(-1,-1); last_end=None
    while True:
        with lock:
            lock.wait_for(lambda: len(samples)>=(1 if resolve_input(mode,input_choice)=='image' else window) and (samples[-1][1],version)!=previous)
            current=mode;kind=resolve_input(current,input_choice);count=1 if kind=='image' else window;clip=list(samples)[-count:];rev=version;requested_resolution=resolution;requested_tiles=max_tiles;selected_region=region;previous=(clip[-1][1],rev)
            prompt=prompt_info(current,kind)['full']; desired=model_choice;loc_query=location_prompt(current)
            state.update(model='loading' if loaded_key!=desired else 'analyzing')
        try:
            if loaded_key!=desired or model is None:
                if model is not None and hasattr(model,'close'):model.close()
                model=None;loaded_key=None;gc.collect();torch.cuda.empty_cache()
                with inference_lock:model=EagleSmall();loaded_key='2b'
                update(loaded_model=loaded_key)
            start=time.perf_counter(); update(model='analyzing')
            frames=[item[2] for item in clip]
            # Bound the total tile budget for this 8 GB GPU; never silently claim
            # that a larger source image means a larger model tensor.
            initial_tiles=min(requested_tiles,max(1,48//count))
            attempts=[(requested_resolution,t) for t in sorted({initial_tiles,*[v for v in TILE_OPTIONS if v<initial_tiles]},reverse=True)]
            attempts += [(r,1) for r in sorted(RESOLUTION_PROFILES,reverse=True) if r<requested_resolution]
            zones=[REGIONS['full']]
            reviews=[];winner=None;all_tiles=0
            for zone_name,(a,b,c,d) in zones:
                with lock:
                    if rev!=version:break
                    state.update(scan_progress=f'{len(reviews)+1}/{len(zones)}',scan_zone=zone_name)
                areas=[f[round(b*f.shape[0]):round(d*f.shape[0]),round(a*f.shape[1]):round(c*f.shape[1])] for f in frames]
                images=[Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)) for f in areas]
                for candidate,tiles in attempts:
                    try:
                        with inference_lock:
                            raw=(model.ask_image(images[0],prompt,max_tokens=48,max_tiles=tiles,max_side=candidate) if kind=='image' else model.ask_video(images,prompt,fps=SAMPLE_FPS,max_tokens=48,max_tiles=tiles,max_side=candidate)).strip()
                        break
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        if (candidate,tiles)==attempts[-1]:raise
                visual=dict(model.last_video_info);all_tiles+=visual['total_tiles']
                match=re.search(r'^\s*(YES|NO|UNKNOWN|PRESENT|ABSENT|UNCERTAIN)\b',raw,re.I)
                answer=match.group(1).lower() if match else 'unknown'
                pres={'yes':'present','no':'absent','unknown':'uncertain','present':'present','absent':'absent','uncertain':'uncertain'}[answer]
                reviews.append({'region':zone_name,'presence':pres,'evidence':raw,'tiles':visual['total_tiles']})
                if winner is None or pres=='present' or (pres=='uncertain' and winner[0]=='absent'):
                    winner=(pres,areas,visual,candidate,tiles,zone_name)
                if pres=='present':break
            with lock:
                if rev!=version:continue
            presence,areas,visual,used_resolution,tiles,winning_zone=winner
            input_size=visual['frame_sizes'][-1]
            raw='\n\n'.join(f"[{r['region']}] {r['evidence']}" for r in reviews)
            result={'present':'anomaly','absent':'normal','uncertain':'uncertain'}[presence]
            # The output is a scene-level observation, never a confirmed incident.
            picture=jpeg(areas[0]) if kind=='image' else montage(areas); elapsed=time.perf_counter()-start
            # Persist actual model-positive samples, with wall-clock event times.
            with lock:
                if rev!=version: continue
                event_id=None; history_error=None
                try:
                    wall=time.time(); mono=time.monotonic()
                    event_id=history.record(result,current,MODES[current][0],raw,frames,picture,
                                            wall-(mono-clip[0][0]),wall-(mono-clip[-1][0]),SAMPLE_FPS,prompt=prompt,location_query=loc_query)
                except Exception as exc: history_error=type(exc).__name__
                clip_image=picture; review_no+=1
                gap=max(0,clip[0][0]-last_end) if last_end is not None else 0
                last_end=clip[-1][0]
                state.update(model='ready',result=result,presence=presence,evidence=raw,reviews=review_no,review_frame=clip[-1][1],
                             clip_seconds=round(clip[-1][0]-clip[0][0],2),sample_count=len(clip),
                             inference_seconds=round(elapsed,2),reviewed_at=time.time(),tiles_per_frame=tiles,
                             coverage_gap_seconds=round(gap,2),history_event=event_id,history_error=history_error,
                             used_resolution=used_resolution,input_size=input_size,total_tiles=all_tiles,tile_size=visual['tile_size'],used_region=selected_region,
                             scan_progress=f'{len(reviews)}/{len(zones)}',scan_zone=winning_zone,zone_results=reviews,
                             prompt_custom=prompt_info(current,kind)['custom'],model_choice=desired,input_kind=kind,
                             location_enabled=False,location_status='history_only',boxes=[])
                lock.notify_all()
        except Exception as exc:
            with lock:
                if rev==version: state.update(model='error',error=type(exc).__name__)
                lock.notify_all()
            time.sleep(2)


PAGE=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Eagle 视频异常分析</title><style>body{max-width:1320px;margin:24px auto;padding:0 14px;background:#111b25;color:#ecf4fc;font:16px system-ui}section{display:flex;align-items:center;gap:12px;flex-wrap:wrap;background:#203040;padding:16px;border-radius:12px}select{font:inherit;color:#fff;background:#293e51;border:1px solid #7890a4;border-radius:8px;padding:9px}main{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:800px){main{grid-template-columns:1fr}}img{width:100%;background:#0a1119;min-height:80px}pre{white-space:pre-wrap}.hint{color:#b6c6d6}.badge{padding:6px 12px;border-radius:8px;background:#405368}.anomaly{background:#a96112}.normal{background:#21623d}.uncertain{background:#6a6573}</style><h1>Eagle2-2B · 视频异常行为分析</h1><section><label for="mode">检测类型</label><select id="mode" disabled></select><span id="status">连接中</span><strong id="badge" class="badge">等待分析</strong></section><p class="hint">纯 Eagle 视频理解，自动抽取连续四帧分析；不使用 YOLO，不标注个人身份。模型结果仅供人工核实。</p><main><div><h2>实时摄像头</h2><img src="/stream" alt="等待摄像头"></div><div><h2>最近分析的连续帧</h2><img id="clip" hidden alt="等待分析"><pre id="info"></pre><pre id="evidence"></pre></div></main><script>const $=x=>document.getElementById(x);let last=0,changing=false;fetch('/options').then(r=>r.json()).then(d=>{$('mode').replaceChildren(...d.options.map(o=>new Option(o.label,o.id)));$('mode').value=d.selected;$('mode').disabled=false});$('mode').onchange=async()=>{changing=true;$('clip').hidden=true;try{await fetch('/select',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode:$('mode').value})})}finally{changing=false}};async function poll(){try{let s=await(await fetch('/status',{cache:'no-store'})).json();if(!changing)$('mode').value=s.mode;$('status').textContent='摄像头 '+s.camera+' | Eagle '+s.model;$('badge').className='badge '+(s.result||'');$('badge').textContent=({anomaly:'疑似异常',normal:'未见指定异常',uncertain:'不确定'})[s.result]||'等待分析';$('info').textContent='检测类型：'+s.label+' | 采样 '+(s.sample_count??'-')+' 帧 / '+(s.clip_seconds??'-')+' 秒 | 分析 '+(s.inference_seconds??'-')+' 秒';$('evidence').textContent=s.evidence??s.error??'';if(s.result&&!changing){$('clip').hidden=false;if(last!==s.reviews){last=s.reviews;$('clip').src='/clip.jpg?'+last}}else $('clip').hidden=true}catch(e){$('status').textContent='服务不可用'}}poll();setInterval(poll,800);</script></html>'''


PAGE=PAGE.replace('<span id="status">', '<label for="window">采样窗口</label><select id="window" disabled><option value="8">8 帧（约 4 秒）</option><option value="16">16 帧（约 8 秒）</option></select><span id="status">')
PAGE=PAGE.replace('自动抽取连续四帧分析','以 2 FPS 自动抽取最近 8 或 16 帧进行滑动窗口分析')
PAGE=PAGE.replace('模型结果仅供人工核实。','只要指定行为可见，就按设定记录为疑似异常；不依据模型对行为是否正常的常识判断。模型结果仅供人工核实。')
PAGE=PAGE.replace("$('mode').value=d.selected;$('mode').disabled=false", "$('mode').value=d.selected;$('window').value=d.window;$('mode').disabled=false;$('window').disabled=false")
PAGE=PAGE.replace("$('mode').onchange=async()=>", "$('mode').onchange=$('window').onchange=async()=>")
PAGE=PAGE.replace("JSON.stringify({mode:$('mode').value})", "JSON.stringify({mode:$('mode').value,window:Number($('window').value)})")
PAGE=PAGE.replace("if(!changing)$('mode').value=s.mode;", "if(!changing){$('mode').value=s.mode;$('window').value=s.window;}")
PAGE=PAGE.replace("+' 秒';$('evidence')", "+' 秒 | 时间覆盖间隔 '+(s.coverage_gap_seconds??'-')+' 秒';$('evidence')")
PAGE=PAGE.replace('<strong id="badge"', '<a href="/history-view" target="_blank" style="color:#a5d9ff">异常历史记录 →</a><strong id="badge"')
PAGE=PAGE.replace("$('evidence').textContent=s.evidence??s.error??''", "$('evidence').textContent=(s.evidence??s.error??'')+(s.history_error?' | 历史保存失败：'+s.history_error:s.history_event?' | 已保存异常记录':'')")
PAGE=PAGE.replace('<main>', r'''<details style="margin:14px 0;background:#203040;padding:16px;border-radius:12px" open><summary style="cursor:pointer;font-weight:bold">提示词 · 查看 / 编辑</summary><p class="hint">按检测类型单独保存。编辑可立即生效；固定输出规则用于历史记录判定，不随编辑删除。</p><textarea id="promptBody" rows="6" maxlength="6000" style="box-sizing:border-box;width:100%;background:#152432;color:#f1f6fb;border:1px solid #7890a4;border-radius:8px;padding:10px;font:15px system-ui;resize:vertical" disabled></textarea><div style="display:flex;gap:10px;align-items:center;margin:8px 0"><button id="applyPrompt" disabled style="padding:8px;background:#21623d;color:white;border:0;border-radius:6px">应用并保存</button><button id="resetPrompt" disabled style="padding:8px;background:#405368;color:white;border:0;border-radius:6px">恢复默认</button><span id="promptStatus" role="status"></span></div><details><summary>实际发送的完整提示词预览</summary><pre id="fullPrompt" style="white-space:pre-wrap;overflow-wrap:anywhere"></pre></details></details><main>''')
PAGE=PAGE.replace("$('mode').disabled=false;$('window').disabled=false", "$('mode').disabled=false;$('window').disabled=false;loadPrompt(d.selected)")
PAGE=PAGE.replace("async()=>{changing=true;$('clip').hidden=true;try{await fetch('/select'", "async()=>{if(promptDirty&&editorMode!==$('mode').value){if(!confirm('切换检测类型将放弃未保存的提示词修改，继续？')){$('mode').value=editorMode;return}promptDirty=false}changing=true;$('clip').hidden=true;try{await fetch('/select'")
PAGE=PAGE.replace("finally{changing=false}};async function poll()", "finally{changing=false;loadPrompt($('mode').value)}};async function poll()")
PAGE=PAGE.replace("$('window').value=s.window;}", "$('window').value=s.window;if(editorMode!==s.mode&&!promptDirty)loadPrompt(s.mode);}")
PAGE=PAGE.replace('poll();setInterval(poll,800);', r'''let editorMode=null,loadingMode=null,promptRules='',promptDirty=false;function previewPrompt(){$('fullPrompt').textContent=$('promptBody').value+'\n\n'+promptRules}async function loadPrompt(key,force=false){if(!key||(!force&&(editorMode===key||loadingMode===key)))return;if(promptDirty&&editorMode!==key){if(!confirm('当前提示词有未保存修改，切换检测类型会放弃这些修改。继续？'))return}loadingMode=key;try{const r=await fetch('/prompt?mode='+encodeURIComponent(key),{cache:'no-store'});if(!r.ok)throw Error();const d=await r.json();if(loadingMode!==key)return;editorMode=key;promptRules=d.rules;$('promptBody').value=d.body;promptDirty=false;previewPrompt();$('promptBody').disabled=$('applyPrompt').disabled=$('resetPrompt').disabled=false;$('promptStatus').textContent=d.custom?'自定义提示词已生效':'当前使用默认提示词'}catch(e){$('promptStatus').textContent='提示词读取失败'}finally{if(loadingMode===key)loadingMode=null}}$('promptBody').oninput=()=>{promptDirty=true;previewPrompt();$('promptStatus').textContent='有未保存修改'};async function savePrompt(reset){if(!editorMode)return;if(reset&&!confirm('恢复该检测类型的默认提示词？'))return;try{const r=await fetch('/prompt',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode:editorMode,text:$('promptBody').value,reset})});const d=await r.json();if(!r.ok)throw Error(d.error);promptRules=d.rules;$('promptBody').value=d.body;promptDirty=false;previewPrompt();$('promptStatus').textContent='已保存，下一轮分析生效'}catch(e){$('promptStatus').textContent='保存失败：'+e.message}}$('applyPrompt').onclick=()=>savePrompt(false);$('resetPrompt').onclick=()=>savePrompt(true);poll();setInterval(poll,800);''')
PAGE=PAGE.replace('<main>', r'''<details style="margin:14px 0;background:#203040;padding:16px;border-radius:12px"><summary style="cursor:pointer;font-weight:bold">自定义异常行为 · 新增检测类型</summary><p class="hint">填写行为名称和可见的判断依据。新增类型立即进入检测菜单，并自动纳入综合异常模式。</p><div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center"><label>名称 <input id="behaviorName" maxlength="30" placeholder="例如：抽烟" style="padding:8px;background:#152432;color:white;border:1px solid #7890a4;border-radius:7px"></label><button id="addBehavior" style="padding:8px;background:#21623d;color:white;border:0;border-radius:6px">新增行为</button><span id="behaviorStatus" role="status"></span></div><textarea id="behaviorDescription" rows="3" maxlength="300" placeholder="描述肉眼可见的动作或证据，不要描述身份或主观动机" style="margin:10px 0;box-sizing:border-box;width:100%;background:#152432;color:white;border:1px solid #7890a4;border-radius:7px;padding:9px;resize:vertical"></textarea><p id="combinedTypes" class="hint"></p><ul id="customTypes"></ul></details><main>''')
PAGE=PAGE.replace('loadPrompt(d.selected)});', 'loadPrompt(d.selected);renderBehaviorTypes(d)});')
PAGE=PAGE.replace('poll();setInterval(poll,800);', r'''function renderBehaviorTypes(d){$('combinedTypes').textContent='综合异常包含：'+d.included.join('、');$('customTypes').replaceChildren(...d.custom.map(x=>{let li=document.createElement('li');li.textContent=x.label+'：'+x.description;return li}))}async function refreshBehaviorTypes(){let d=await(await fetch('/options',{cache:'no-store'})).json();$('mode').replaceChildren(...d.options.map(o=>new Option(o.label,o.id)));$('mode').value=d.selected;renderBehaviorTypes(d);if(editorMode==='general'){if(promptDirty){let p=await(await fetch('/prompt?mode=general')).json();promptRules=p.rules;previewPrompt()}else await loadPrompt('general',true)}}$('addBehavior').onclick=async()=>{let name=$('behaviorName').value.trim(),description=$('behaviorDescription').value.trim();if(!name||!description){$('behaviorStatus').textContent='请填写名称及判断描述';return}$('addBehavior').disabled=true;try{let r=await fetch('/custom-type',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name,description})});let d=await r.json();if(!r.ok)throw Error(d.error);$('behaviorName').value='';$('behaviorDescription').value='';await refreshBehaviorTypes();$('behaviorStatus').textContent='已新增并纳入综合异常：'+d.label}catch(e){$('behaviorStatus').textContent='新增失败：'+e.message}finally{$('addBehavior').disabled=false}};poll();setInterval(poll,800);''')
PAGE=PAGE.replace("li.textContent=x.label+'：'+x.description;return li", "li.textContent=x.label+'：'+x.description;let b=document.createElement('button');b.textContent='删除';b.style.cssText='margin-left:10px;padding:5px 9px;background:#823d3d;color:white;border:0;border-radius:6px;cursor:pointer';b.onclick=()=>deleteBehavior(x,b);li.append(b);return li")
PAGE=PAGE.replace("if(editorMode==='general'){if(promptDirty)", "if(editorMode!==d.selected){if(!d.options.some(x=>x.id===editorMode)){promptDirty=false;editorMode=null}await loadPrompt(d.selected,true)}else if(editorMode==='general'){if(promptDirty)")
PAGE=PAGE.replace('poll();setInterval(poll,800);', r'''async function deleteBehavior(x,b){if(!confirm('删除自定义检测类型「'+x.label+'」？将从综合异常移除，历史记录保留。'))return;b.disabled=true;try{let r=await fetch('/custom-type-delete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:x.id})});let d=await r.json();if(!r.ok)throw Error(d.error);if(editorMode===x.id){promptDirty=false;editorMode=null}await refreshBehaviorTypes();$('behaviorStatus').textContent='已删除：'+x.label}catch(e){$('behaviorStatus').textContent='删除失败：'+e.message;b.disabled=false}}poll();setInterval(poll,800);''')
PAGE=PAGE.replace('<span id="status">', '<label for="resolution">推理图片长边</label><select id="resolution" disabled><option value="448">448 px · 快速</option><option value="896">896 px · 平衡</option><option value="1280">1280 px · 高清</option></select><span id="status">')
PAGE=PAGE.replace("$('window').value=d.window;$('mode').disabled=false", "$('window').value=d.window;$('resolution').value=d.resolution;$('resolution').disabled=false;$('mode').disabled=false")
PAGE=PAGE.replace("$('mode').onchange=$('window').onchange=", "$('mode').onchange=$('window').onchange=$('resolution').onchange=")
PAGE=PAGE.replace("window:Number($('window').value)", "window:Number($('window').value),resolution:Number($('resolution').value)")
PAGE=PAGE.replace("$('window').value=s.window;if(editorMode", "$('window').value=s.window;$('resolution').value=s.resolution;if(editorMode")
PAGE=PAGE.replace("+' 秒 | 时间覆盖间隔 '+(s.coverage_gap_seconds??'-')+' 秒'", "+' 秒 | 输入 '+(s.input_size?s.input_size.join('×'):'-')+' | 实际切块 '+(s.total_tiles??'-')+' | 每帧最多 '+(s.tiles_per_frame??'-')+' | 时间覆盖间隔 '+(s.coverage_gap_seconds??'-')+' 秒'+(s.used_resolution&&s.used_resolution!==s.resolution?' | 显存限制：已降级':'')")
PAGE=PAGE.replace('<option value="8">8 帧', '<option value="4">4 帧（约 2 秒）</option><option value="8">8 帧')
PAGE=PAGE.replace('<option value="1280">1280 px · 高清</option></select>', '<option value="1280">1280 px · 高清</option><option value="1920">1920 px · 超清</option></select><label for="maxTiles">每帧最大分块</label><select id="maxTiles">'+''.join(f'<option value="{n}">{n} 块</option>' for n in TILE_OPTIONS)+'</select><label for="region">分析区域</label><select id="region">'+''.join(f'<option value="{k}">{v[0]}</option>' for k,v in REGIONS.items())+'</select>')
PAGE=PAGE.replace("$('resolution').value=d.resolution;", "$('resolution').value=d.resolution;$('maxTiles').value=d.max_tiles;$('region').value=d.region;")
PAGE=PAGE.replace("$('resolution').onchange=", "$('resolution').onchange=$('maxTiles').onchange=$('region').onchange=")
PAGE=PAGE.replace("resolution:Number($('resolution').value)", "resolution:Number($('resolution').value),max_tiles:Number($('maxTiles').value),region:$('region').value")
PAGE=PAGE.replace("$('resolution').value=s.resolution;", "$('resolution').value=s.resolution;$('maxTiles').value=s.max_tiles;$('region').value=s.region;")
PAGE=PAGE.replace("s.used_resolution&&s.used_resolution!==s.resolution", "s.used_resolution&&(s.used_resolution!==s.resolution||s.tiles_per_frame<s.max_tiles)")
PAGE=PAGE.replace("' | 实际切块 '+", "' | 区域 '+$('region').selectedOptions[0].text+' | 实际切块 '+")
PAGE=PAGE.replace('<select id="region">','<select id="region" disabled>')
PAGE=PAGE.replace("$('status').textContent='摄像头 '+s.camera+' | Eagle '+s.model;", "$('status').textContent='摄像头 '+s.camera+' | Eagle '+s.model+(s.region==='scan'&&s.scan_progress?' | 分区 '+s.scan_progress+' '+(s.scan_zone??''):'');")
PAGE=PAGE.replace('<span id="status">','<label for="modelChoice">推理模型</label><select id="modelChoice">'+''.join(f'<option value="{k}">{v}</option>' for k,v in MODEL_OPTIONS.items())+'</select><span id="status">')
PAGE=PAGE.replace('Eagle2-2B · 视频异常行为分析','Eagle · 视频异常行为分析')
PAGE=PAGE.replace("$('region').value=d.region;", "$('region').value=d.region;$('modelChoice').value=d.model_choice;")
PAGE=PAGE.replace("$('region').onchange=", "$('region').onchange=$('modelChoice').onchange=")
PAGE=PAGE.replace("region:$('region').value", "region:$('region').value,model_choice:$('modelChoice').value")
PAGE=PAGE.replace("$('region').value=s.region;", "$('region').value=s.region;$('modelChoice').value=s.model_choice;")
PAGE=PAGE.replace("+' | Eagle '+s.model", "+' | '+(s.loaded_model==='8b'?'Eagle2.5-8B':s.loaded_model==='2b'?'Eagle2-2B':'Eagle')+' '+s.model")
PAGE=PAGE.replace('<select id="modelChoice">','<select id="modelChoice" disabled>')
PAGE=PAGE.replace("(s.loaded_model==='8b'?'Eagle2.5-8B':s.loaded_model==='2b'?'Eagle2-2B':'Eagle')", "'Eagle2-2B'")
PAGE=PAGE.replace('<span id="status">','<label for="inputChoice">输入方式</label><select id="inputChoice">'+''.join(f'<option value="{k}">{v}</option>' for k,v in INPUT_OPTIONS.items())+'</select><span id="status">')
PAGE=PAGE.replace("$('modelChoice').value=d.model_choice;", "$('modelChoice').value=d.model_choice;$('inputChoice').value=d.input_choice;")
PAGE=PAGE.replace("$('modelChoice').onchange=", "$('modelChoice').onchange=$('inputChoice').onchange=")
PAGE=PAGE.replace("model_choice:$('modelChoice').value", "model_choice:$('modelChoice').value,input_choice:$('inputChoice').value")
PAGE=PAGE.replace("$('modelChoice').value=s.model_choice;", "$('modelChoice').value=s.model_choice;$('inputChoice').value=s.input_choice;")
PAGE=PAGE.replace("'检测类型：'+s.label", "'检测类型：'+s.label+' | '+(s.input_kind==='image'?'单图':'视频')")
PAGE=PAGE.replace("loadPrompt($('mode').value)}};", "loadPrompt($('mode').value,!promptDirty)}};")
PAGE=PAGE.replace("let editorMode=null,loadingMode=null,", "let editorMode=null,editorKind=null,loadingMode=null,")
PAGE=PAGE.replace("editorMode=key;promptRules=d.rules;", "editorMode=key;editorKind=d.kind;promptRules=d.rules;")
PAGE=PAGE.replace("{mode:editorMode,text:", "{mode:editorMode,kind:editorKind,text:")
PAGE=PAGE.replace('<span id="status">','<span class="hint">人员定位：仅在历史记录查看证据时执行</span><span id="status">')
PAGE=PAGE.replace('模型结果仅供人工核实。','16 帧窗口受显存限制每帧最多 2 块；8 帧高清模式最多 4 块。模型结果仅供人工核实。')

# Keep both video views above settings and editors, without changing their IDs.
_video_start=PAGE.index('<main>');_video_end=PAGE.index('</main>',_video_start)+len('</main>')
_video_panel=PAGE[_video_start:_video_end]
PAGE=(PAGE[:_video_start]+PAGE[_video_end:]).replace('</h1>','</h1>'+_video_panel,1)

# History is a primary navigation action; keep it above both video views.
PAGE=PAGE.replace('<a href="/history-view" target="_blank" style="color:#a5d9ff">异常历史记录 →</a>','',1)
PAGE=PAGE.replace('<h1>Eagle · 视频异常行为分析</h1>', '<header class="page-header"><h1>Eagle · 视频异常行为分析</h1><a class="history-link" href="/history-view" target="_blank" rel="noopener">异常历史记录 →</a></header><div id="alertBanner" role="status" aria-live="polite" hidden></div>',1)
PAGE=PAGE.replace('<main><div><h2>实时摄像头</h2><img src="/stream" alt="等待摄像头"></div>', '<main id="videoViews"><div><h2>实时摄像头</h2><div class="camera-alert-frame"><img src="/stream" alt="等待摄像头"></div></div>',1)
PAGE=PAGE.replace('</style>', '''
.page-header{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;margin-bottom:8px}.page-header h1{margin:0}.history-link{display:inline-flex;align-items:center;gap:8px;padding:11px 16px;border:1px solid #76a8ca;border-radius:8px;background:#28455d;color:#e5f5ff;text-decoration:none;font-weight:600;white-space:nowrap}.history-link:hover{background:#37617f}.history-link:focus-visible{outline:3px solid #a5d9ff;outline-offset:3px}
.camera-alert-frame{position:relative;line-height:0;border-radius:7px;overflow:hidden;outline:3px solid transparent;outline-offset:-3px}.camera-alert-frame img{display:block}.camera-alert-frame::after{content:"";position:absolute;inset:0;pointer-events:none;border:5px solid #ff3535;border-radius:7px;background:rgba(255,30,30,.10);opacity:0}.alert-active .camera-alert-frame::after{animation:camera-alert-pulse 1.4s ease-in-out infinite}.alert-active .camera-alert-frame{outline-color:#e63a3a}
#alertBanner{background:#802727;border:1px solid #ff6666;border-radius:8px;color:#fff;padding:11px 15px;font-weight:700;margin:10px 0 4px}#alertBanner[hidden]{display:none}@keyframes camera-alert-pulse{0%,100%{opacity:.40}50%{opacity:1}}@media(prefers-reduced-motion:reduce){.alert-active .camera-alert-frame::after{animation:none;opacity:.85}}
</style>''',1)
PAGE=PAGE.replace("$('badge').className='badge '+(s.result||'');", "setCameraAlert(!changing&&s.camera==='connected'&&s.result==='anomaly',s.label);$('badge').className='badge '+(s.result||'');",1)
PAGE=PAGE.replace("catch(e){$('status').textContent='服务不可用'}", "catch(e){setCameraAlert(false);$('status').textContent='服务不可用'}",1)
PAGE=PAGE.replace("async function poll(){", "function setCameraAlert(on,label){$('videoViews').classList.toggle('alert-active',!!on);const b=$('alertBanner');b.hidden=!on;const msg=on?'⚠ 疑似异常：'+(label||'指定行为'):' ';if(b.textContent!==msg)b.textContent=msg}async function poll(){",1)

HISTORY_PAGE=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>异常历史记录</title><style>body{max-width:1200px;margin:24px auto;padding:0 14px;background:#111b25;color:#ecf4fc;font:16px system-ui}a{color:#aad9ff}button,select{font:inherit;color:white;background:#2a4358;border:1px solid #7890a4;border-radius:7px;padding:8px}section{background:#203040;padding:14px;border-radius:9px;margin:10px 0}img{max-width:100%;background:#080d13}pre{white-space:pre-wrap}.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.muted{color:#acbece}</style><h1>疑似异常行为 · 本地历史</h1><p class="muted">只保存 Eagle 判为异常的采样片段，非完整监控录像；模型结果需要人工核实。重叠的连续异常合并为一个事件。</p><div class="row"><a href="/">返回实时分析</a><button id="reload">刷新记录</button><span id="count"></span></div><div id="list"></div><section id="detail" hidden><h2 id="title"></h2><pre id="evidence"></pre><div class="row"><label>证据片段 <select id="segment"></select></label><button id="play">播放采样帧</button><a id="download" hidden>下载 AVI</a></div><img id="preview" alt="事件采样图"></section><script>
const $=x=>document.getElementById(x);let records=[],active=null,timer=null;const t=x=>new Date(x*1000).toLocaleString('zh-CN');const url=(r,s,n)=>'/history-media/'+r.id+'/'+s.id+'/'+n;function stop(){if(timer!==null)clearInterval(timer);timer=null;$('play').textContent='播放采样帧'}function segment(){stop();if(!active)return;let s=active.segments[Number($('segment').value)];$('preview').src=url(active,s,'preview.jpg');$('download').hidden=!s.video;$('download').href=url(active,s,'clip.avi');$('download').download=active.id+'_'+s.id+'.avi';$('evidence').textContent='事件开始：'+t(active.first_seen)+' | 最近异常：'+t(active.last_seen)+'\n'+s.evidence}function show(r){active=r;$('detail').hidden=false;$('title').textContent=r.label+' · '+t(r.first_seen);$('segment').replaceChildren(...r.segments.map((s,i)=>new Option('片段 '+(i+1)+' · '+t(s.start),i)));segment();$('detail').scrollIntoView({behavior:'smooth'})}$('segment').onchange=segment;$('play').onclick=()=>{if(timer!==null){stop();segment();return}if(!active)return;let s=active.segments[Number($('segment').value)],i=0;function frame(){$('preview').src=url(active,s,'frame_'+String(i).padStart(3,'0')+'.jpg');i++;if(i>=s.frames){stop()}}$('play').textContent='停止';frame();if(i<s.frames)timer=setInterval(frame,1000/s.fps)};async function load(){try{records=await(await fetch('/history',{cache:'no-store'})).json();$('count').textContent='最近 '+records.length+' 条事件';$('list').replaceChildren(...records.map(r=>{let s=document.createElement('section'),h=document.createElement('h3'),p=document.createElement('p'),b=document.createElement('button');h.textContent=r.label+' · '+t(r.first_seen);p.textContent='疑似异常 | '+r.detections+' 次阳性判定 | '+r.segments.length+' 个片段 | '+r.first_evidence;b.textContent='查看证据';b.onclick=()=>show(r);s.append(h,p,b);return s}));if(!records.length)$('count').textContent='暂无异常记录'}catch(e){$('count').textContent='读取失败'}}$('reload').onclick=load;load();</script></html>'''


HISTORY_PAGE=HISTORY_PAGE.replace('<span id="count"></span>', '<label><input type="checkbox" id="allcheck"> 全选当前列表</label><button id="deleteSelected" disabled>删除所选</button><button id="deleteAll" style="background:#823d3d" disabled>一键清空全部</button><span id="count"></span><span id="deleteStatus" role="status"></span>')
HISTORY_PAGE=HISTORY_PAGE.replace('s.append(h,p,b);return s', "let c=document.createElement('input');c.type='checkbox';c.dataset.event=r.id;c.setAttribute('aria-label','选择 '+r.label+' '+t(r.first_seen));c.onchange=selectionChanged;s.append(c,h,p,b);return s")
HISTORY_PAGE=HISTORY_PAGE.replace("if(!records.length)$('count').textContent='暂无异常记录'", "if(!records.length)$('count').textContent='暂无异常记录';selectionChanged()")
HISTORY_PAGE=HISTORY_PAGE.replace("+s.evidence}function show", r"+s.evidence+(active.prompt?'\n\n实际提示词：\n'+active.prompt:'')}function show")
HISTORY_PAGE=HISTORY_PAGE.replace('<img id="preview" alt="事件采样图">','<img id="preview" alt="事件采样图"><h3>LocateAnything-3B 人员定位（候选框）</h3><div class="row"><label>定位帧 <select id="locationFrame"></select></label><button id="locateEvidence">定位所选帧</button><span id="locationStatus" role="status"></span></div><img id="locationImage" hidden alt="定位证据图"><p class="muted">自动定位当前片段最后一帧；可切换查看其他帧。候选框需人工核实，原始证据不变。</p>')
HISTORY_PAGE=HISTORY_PAGE.replace("let records=[],active=null,timer=null;", "let records=[],active=null,timer=null,locRequest=0;")
HISTORY_PAGE=HISTORY_PAGE.replace("+active.prompt:'')}function show", "+active.prompt:'');$('locationFrame').replaceChildren(...Array.from({length:s.frames},(_,i)=>new Option('第 '+(i+1)+' 帧 · '+(i/s.fps).toFixed(1)+'s',i)));$('locationFrame').value=String(s.frames-1);locateEvidence()}function show")
HISTORY_PAGE=HISTORY_PAGE.replace("$('segment').onchange=segment;", r'''async function locateEvidence(){if(!active)return;const request=++locRequest,r=active,s=r.segments[Number($('segment').value)],frame=Number($('locationFrame').value);$('locationStatus').textContent='等待定位／正在分析…';$('locationImage').hidden=true;$('locateEvidence').disabled=true;try{const resp=await fetch('/history-locate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({event:r.id,segment:s.id,frame})});const data=await resp.json();if(request!==locRequest)return;if(!resp.ok)throw Error(data.error);$('locationImage').src='data:image/jpeg;base64,'+data.image;$('locationImage').hidden=false;$('locationStatus').textContent=(data.boxes.length?'候选框 '+data.boxes.length+' 个':'本帧未定位到匹配人员')+(data.cached?'（已缓存）':'')}catch(e){if(request===locRequest)$('locationStatus').textContent='定位失败：'+e.message}finally{if(request===locRequest)$('locateEvidence').disabled=false}}$('locateEvidence').onclick=locateEvidence;$('locationFrame').onchange=locateEvidence;$('segment').onchange=segment;''')
HISTORY_PAGE=HISTORY_PAGE.replace("$('reload').onclick=load;load();", r'''function checks(){return [...document.querySelectorAll('input[data-event]')]}function selectionChanged(){let c=checks(),n=c.filter(x=>x.checked).length;$('allcheck').disabled=!c.length;$('allcheck').checked=!!c.length&&n===c.length;$('allcheck').indeterminate=n>0&&n<c.length;$('deleteSelected').disabled=!n;$('deleteAll').disabled=!records.length;$('deleteSelected').textContent='删除所选'+(n?' ('+n+')':'')} $('allcheck').onchange=()=>{checks().forEach(c=>c.checked=$('allcheck').checked);selectionChanged()};async function removeRecords(all){const ids=checks().filter(c=>c.checked).map(c=>c.dataset.event);if(!all&&!ids.length)return;if(!confirm(all?'确认清空全部历史记录？记录会移至本地回收目录。':'确认删除选中的 '+ids.length+' 条记录？'))return;$('deleteSelected').disabled=$('deleteAll').disabled=true;try{const r=await fetch('/history-delete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({all,ids})});const d=await r.json();if(!r.ok)throw Error(d.error);stop();active=null;$('detail').hidden=true;$('deleteStatus').textContent='已移除 '+d.deleted+' 条记录';await load()}catch(e){$('deleteStatus').textContent='删除失败';selectionChanged()}}$('deleteSelected').onclick=()=>removeRecords(false);$('deleteAll').onclick=()=>removeRecords(true);$('reload').onclick=load;load();''')


# Open evidence in a modal rather than appending it after the entire event list.
_detail_start=HISTORY_PAGE.index('<section id="detail" hidden>')
_detail_end=HISTORY_PAGE.index('</section><script>',_detail_start)+len('</section>')
HISTORY_PAGE=HISTORY_PAGE[:_detail_start]+r'''<dialog id="detail" aria-labelledby="title"><header class="detail-header"><h2 id="title"></h2><button id="closeDetail" type="button" autofocus>关闭 ✕</button></header><div class="detail-content"><div class="evidence-grid"><div class="evidence-card"><h3>原始采样证据</h3><div class="row"><label>证据片段 <select id="segment"></select></label><button id="play" type="button">播放采样帧</button><a id="download" hidden>下载 AVI</a></div><img id="preview" alt="事件采样图"></div><div class="evidence-card"><h3>LocateAnything-3B 人员定位（候选框）</h3><div class="row"><label>定位帧 <select id="locationFrame"></select></label><button id="locateEvidence" type="button">定位所选帧</button></div><p id="locationStatus" role="status" aria-live="polite" class="muted"></p><img id="locationImage" hidden alt="定位证据图"><p class="muted">自动定位当前片段最后一帧；可切换其他帧。候选框需人工核实，原始证据不变。</p></div></div><details class="evidence-description" open><summary>模型判断及实际提示词</summary><pre id="evidence"></pre></details></div></dialog>'''+HISTORY_PAGE[_detail_end:]
HISTORY_PAGE=HISTORY_PAGE.replace('</style>', '''
#detail{position:fixed;box-sizing:border-box;width:min(1180px,calc(100% - 32px));max-width:none;max-height:calc(100dvh - 32px);margin:auto;padding:0;border:1px solid #607f9c;border-radius:14px;background:#182735;color:#ecf4fc;overflow:auto;box-shadow:0 18px 70px #000a}#detail::backdrop{background:rgba(4,10,15,.78)}#detail:not([open]){display:none}.detail-header{position:sticky;top:0;z-index:2;display:flex;align-items:center;justify-content:space-between;gap:14px;padding:13px 18px;background:#263c50;border-bottom:1px solid #48647b}.detail-header h2{margin:0;font-size:1.25rem;overflow-wrap:anywhere}.detail-header button{white-space:nowrap;cursor:pointer}.detail-content{padding:16px 18px}.evidence-grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px;align-items:start}.evidence-card{min-width:0;background:#203040;border-radius:9px;padding:12px}.evidence-card h3{margin:0 0 10px;font-size:1rem}.evidence-card .row{gap:8px;margin-bottom:10px}.evidence-card img{width:100%;height:auto;display:block;border-radius:5px}.evidence-card img[hidden]{display:none}.evidence-card #locationStatus{margin:8px 0;min-height:1.25em}.evidence-description{margin-top:16px;padding:12px;background:#203040;border-radius:8px}.evidence-description summary{cursor:pointer;font-weight:600}.evidence-description pre{margin-bottom:0;overflow-wrap:anywhere}@media(max-width:760px){.evidence-grid{grid-template-columns:1fr}#detail{width:calc(100% - 16px);max-height:calc(100dvh - 16px)}.detail-content{padding:10px}.detail-header{padding:10px}}
</style>''',1)
HISTORY_PAGE=HISTORY_PAGE.replace("active=r;$('detail').hidden=false;", "active=r;",1)
HISTORY_PAGE=HISTORY_PAGE.replace("segment();$('detail').scrollIntoView({behavior:'smooth'})", "if(!$('detail').open)$('detail').showModal();$('detail').scrollTop=0;segment()",1)
HISTORY_PAGE=HISTORY_PAGE.replace("$('detail').hidden=true;", "if($('detail').open)$('detail').close();",1)
HISTORY_PAGE=HISTORY_PAGE.replace("$('reload').onclick=load;load();", "$('closeDetail').onclick=()=>$('detail').close();$('detail').addEventListener('close',()=>{stop();active=null;locRequest++;$('locationImage').hidden=true});$('reload').onclick=load;load();",1)

# Evidence localization is explicitly opt-in for each opened event.
PAGE=PAGE.replace('人员定位：仅在历史记录查看证据时执行','人员定位：在历史证据中按需开启')
HISTORY_PAGE=HISTORY_PAGE.replace('<h3>LocateAnything-3B 人员定位（候选框）</h3>', '<h3>LocateAnything-3B 人员定位（可选）</h3><label class="location-opt-in"><input id="enableLocation" type="checkbox"> 启用人员定位</label>',1)
HISTORY_PAGE=HISTORY_PAGE.replace('<select id="locationFrame"></select>','<select id="locationFrame" disabled></select>',1)
HISTORY_PAGE=HISTORY_PAGE.replace('<button id="locateEvidence" type="button">','<button id="locateEvidence" type="button" disabled>',1)
HISTORY_PAGE=HISTORY_PAGE.replace('自动定位当前片段最后一帧；可切换查看其他帧。候选框需人工核实，原始证据不变。','默认不进行定位。勾选后定位当前片段最后一帧，可切换其他帧。候选框需人工核实，原始证据不变。',1)
HISTORY_PAGE=HISTORY_PAGE.replace('</style>', '.location-opt-in{display:flex;align-items:center;gap:8px;padding:10px 12px;border:1px solid #607f9c;border-radius:7px;background:#263c50;margin:0 0 12px;cursor:pointer}.location-opt-in input{width:18px;height:18px;accent-color:#68b9ef}.evidence-card button:disabled,.evidence-card select:disabled{opacity:.5;cursor:not-allowed}</style>',1)
HISTORY_PAGE=HISTORY_PAGE.replace("async function locateEvidence(){if(!active)return;", "function setLocationOption(on){$('enableLocation').checked=on;$('locationFrame').disabled=!on;$('locateEvidence').disabled=!on;if(!on){locRequest++;$('locationImage').hidden=true;$('locationStatus').textContent='未开启人员定位，勾选后执行'}}async function locateEvidence(){if(!active||!$('enableLocation').checked)return;",1)
HISTORY_PAGE=HISTORY_PAGE.replace("active=r;$('title').textContent", "active=r;setLocationOption(false);$('title').textContent",1)
HISTORY_PAGE=HISTORY_PAGE.replace("$('locateEvidence').onclick=locateEvidence;", "$('enableLocation').onchange=()=>{const on=$('enableLocation').checked;setLocationOption(on);if(on)locateEvidence()};$('locateEvidence').onclick=locateEvidence;",1)
HISTORY_PAGE=HISTORY_PAGE.replace("if(request===locRequest)$('locateEvidence').disabled=false", "if(request===locRequest)$('locateEvidence').disabled=!$('enableLocation').checked",1)
HISTORY_PAGE=HISTORY_PAGE.replace("stop();active=null;locRequest++;$('locationImage').hidden=true", "stop();active=null;setLocationOption(false)",1)

# Compact, server-paged history list; details are loaded only on demand.
HISTORY_PAGE=HISTORY_PAGE.replace('全选当前列表','全选本页',1)
HISTORY_PAGE=HISTORY_PAGE.replace('<div id="list"></div>',r'''<form id="historyFilters" class="history-filters"><label>行为类型 <select id="filterLabel"><option value="">全部类型</option></select></label><label>起始日期 <input id="filterStart" type="date"></label><label>结束日期 <input id="filterEnd" type="date"></label><label class="filter-search">关键词 <input id="filterQuery" maxlength="200" placeholder="搜索行为或证据描述"></label><button type="submit" class="primary">查询</button><button id="clearFilters" type="button">重置</button></form><div class="list-controls row"><label>排序 <select id="historyOrder"><option value="newest">最新在前</option><option value="oldest">最早在前</option></select></label><label>每页 <select id="pageSize"><option value="20">20 条</option><option value="50">50 条</option><option value="100">100 条</option></select></label><span id="listStatus" class="muted" role="status" aria-live="polite"></span></div><div class="history-table-wrap"><table class="history-table"><thead><tr><th scope="col">选择</th><th scope="col">行为类型</th><th scope="col">首次发现</th><th scope="col">最近发现</th><th scope="col">阳性次数</th><th scope="col">片段</th><th scope="col">证据摘要</th><th scope="col">操作</th></tr></thead><tbody id="list"></tbody></table></div><nav class="pagination row" aria-label="历史分页"><button id="firstPage" type="button">首页</button><button id="prevPage" type="button">上一页</button><span id="pageInfo" class="muted"></span><button id="nextPage" type="button">下一页</button><button id="lastPage" type="button">末页</button><label>跳转 <input id="pageJump" type="number" min="1" value="1" aria-label="页码"></label><button id="jumpPage" type="button">前往</button></nav>''',1)
HISTORY_PAGE=HISTORY_PAGE.replace('</style>', '''
.history-filters{display:flex;align-items:end;gap:12px;flex-wrap:wrap;padding:14px;margin:14px 0;background:#203040;border-radius:10px}.history-filters label{display:flex;flex-direction:column;gap:5px;color:#c2d3e1;font-size:.9rem}.history-filters input,.pagination input{font:inherit;color:white;background:#172633;border:1px solid #71899f;border-radius:7px;padding:8px;min-width:0;color-scheme:dark}.filter-search{flex:1;min-width:170px}.primary{background:#2c658b}.list-controls{margin:10px 0}.history-table-wrap{overflow:auto;border:1px solid #385269;border-radius:10px}.history-table{border-collapse:collapse;width:100%;min-width:980px;background:#1b2a38;font-size:.91rem}.history-table th{background:#294156;color:#e1edf6;text-align:left;white-space:nowrap}.history-table td,.history-table th{padding:10px 9px;border-bottom:1px solid #31495c;vertical-align:middle}.history-table tr:last-child td{border-bottom:0}.history-table tbody tr:hover{background:#243a4d}.history-table td:not(.summary-cell){white-space:nowrap}.history-table .summary-cell{max-width:260px;white-space:normal;overflow-wrap:anywhere;line-height:1.4;color:#c8d5e1}.history-table .summary-cell span{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}.history-table td input{width:17px;height:17px;accent-color:#68b9ef}.history-table .type-tag{display:inline-block;padding:4px 8px;border-radius:6px;background:#60441d;color:#ffe2a9;font-weight:600}.history-table .empty-row{text-align:center;padding:28px;color:#acbece}.pagination{justify-content:center;margin:16px 0 24px}.pagination input{width:64px}.pagination button:disabled,button:disabled{opacity:.45;cursor:not-allowed}@media(max-width:760px){.history-filters{gap:8px}.history-filters label{min-width:130px}.history-filters .filter-search{flex-basis:100%}.pagination{gap:6px}}
</style>''',1)
HISTORY_PAGE=HISTORY_PAGE.replace('locRequest=0;', 'locRequest=0,currentPage=1,historyPages=1,historyTotal=0,queryVersion=0,detailVersion=0;',1)
_load_start=HISTORY_PAGE.index('async function load()');_load_end=HISTORY_PAGE.index('function checks()',_load_start)
HISTORY_PAGE=HISTORY_PAGE[:_load_start]+r'''
function renderRows(){
  const body=$('list');body.replaceChildren();
  if(!records.length){const tr=document.createElement('tr'),td=document.createElement('td');td.colSpan=8;td.className='empty-row';td.textContent='没有符合条件的历史记录';tr.append(td);body.append(tr);return}
  for(const r of records){
    const tr=document.createElement('tr');const cell=(text,cls)=>{const td=document.createElement('td');if(cls)td.className=cls;if(text!==undefined)td.textContent=text;tr.append(td);return td};
    const c=document.createElement('input');c.type='checkbox';c.dataset.event=r.id;c.setAttribute('aria-label','选择 '+r.label+' '+t(r.first_seen));c.onchange=selectionChanged;cell().append(c);
    const tag=document.createElement('span');tag.className='type-tag';tag.textContent=r.label;cell().append(tag);
    cell(t(r.first_seen));cell(t(r.last_seen));cell(r.detections);cell(r.segment_count);
    const summary=document.createElement('span');summary.textContent=r.first_evidence||'—';summary.title=r.first_evidence||'';cell(undefined,'summary-cell').append(summary);
    const b=document.createElement('button');b.type='button';b.textContent='查看证据';b.onclick=()=>openEvent(r.id,b);cell().append(b);body.append(tr);
  }
}
async function openEvent(id,b){const seq=++detailVersion;b.disabled=true;b.textContent='读取中…';try{const res=await fetch('/history-event?event='+encodeURIComponent(id),{cache:'no-store'});const data=await res.json();if(seq!==detailVersion)return;if(!res.ok)throw Error(data.error||'读取失败');if(!data.segments?.length)throw Error('该事件没有可查看的证据片段');show(data)}catch(e){if(seq===detailVersion)$('listStatus').textContent='无法打开：'+e.message}finally{b.disabled=false;b.textContent='查看证据'}}
function updatePager(){ $('firstPage').disabled=$('prevPage').disabled=currentPage<=1;$('nextPage').disabled=$('lastPage').disabled=currentPage>=historyPages;$('pageInfo').textContent='第 '+currentPage+' / '+historyPages+' 页';$('pageJump').max=historyPages;$('pageJump').value=currentPage; }
function gotoPage(page){if(!Number.isInteger(page))return;currentPage=Math.max(1,Math.min(historyPages,page));load()}
async function load(){
  const seq=++queryVersion,start=$('filterStart').value,end=$('filterEnd').value;
  if(start&&end&&start>end){$('listStatus').textContent='起始日期不能晚于结束日期';return}
  $('listStatus').textContent='正在读取…';
  const params=new URLSearchParams({page:currentPage,size:$('pageSize').value,label:$('filterLabel').value,start,end,q:$('filterQuery').value.trim(),order:$('historyOrder').value});
  try{const res=await fetch('/history-page?'+params,{cache:'no-store'}),data=await res.json();if(seq!==queryVersion)return;if(!res.ok)throw Error(data.error||'读取失败');
    const selected=$('filterLabel').value;$('filterLabel').replaceChildren(new Option('全部类型',''),...data.labels.map(v=>new Option(v,v)));if(selected&&data.labels.includes(selected))$('filterLabel').value=selected;
    records=data.records;currentPage=data.page;historyPages=data.pages;historyTotal=data.total_all;
    $('count').textContent='全部 '+data.total_all+' 条事件 | 符合条件 '+data.total+' 条';$('listStatus').textContent='';renderRows();updatePager();selectionChanged();
  }catch(e){if(seq===queryVersion)$('listStatus').textContent='读取失败：'+e.message}
}
$('historyFilters').onsubmit=e=>{e.preventDefault();currentPage=1;load()};$('filterLabel').onchange=()=>{currentPage=1;load()};$('clearFilters').onclick=()=>{$('filterLabel').value=$('filterStart').value=$('filterEnd').value=$('filterQuery').value='';currentPage=1;load()};
$('historyOrder').onchange=$('pageSize').onchange=()=>{currentPage=1;load()};$('firstPage').onclick=()=>gotoPage(1);$('prevPage').onclick=()=>gotoPage(currentPage-1);$('nextPage').onclick=()=>gotoPage(currentPage+1);$('lastPage').onclick=()=>gotoPage(historyPages);$('jumpPage').onclick=()=>gotoPage(Number($('pageJump').value));$('pageJump').onkeydown=e=>{if(e.key==='Enter')gotoPage(Number($('pageJump').value))};
'''+HISTORY_PAGE[_load_end:]
HISTORY_PAGE=HISTORY_PAGE.replace("$('deleteAll').disabled=!records.length", "$('deleteAll').disabled=!historyTotal",1)
HISTORY_PAGE=HISTORY_PAGE.replace('确认清空全部历史记录？记录会移至本地回收目录。','确认清空所有 '+"'+historyTotal+'"+' 条历史记录（包括其他页及未筛选出的记录）？记录会移至本地回收目录。',1)

class Handler(BaseHTTPRequestHandler):
    def reply(self,code,data,mime):
        self.send_response(code); self.send_header('Content-Type',mime); self.send_header('Cache-Control','no-store'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
    def js(self,code,data): self.reply(code,json.dumps(data,ensure_ascii=False).encode(),'application/json; charset=utf-8')
    def do_GET(self):
        if self.path=='/': self.reply(200,PAGE.encode(),'text/html; charset=utf-8')
        elif self.path=='/history-view': self.reply(200,HISTORY_PAGE.encode(),'text/html; charset=utf-8')
        elif self.path=='/history': self.js(200,history.list())
        elif urlsplit(self.path).path=='/history-page':
            try:
                params=parse_qs(urlsplit(self.path).query,keep_blank_values=True)
                def param(key,default=''):return params.get(key,[default])[0]
                label=param('label');query=param('q');start=param('start');end=param('end');order=param('order','newest')
                if len(label)>100 or len(query)>200:raise ValueError()
                data=history.page(page=int(param('page','1')),size=int(param('size','20')),label=label,start=start,end=end,query=query,order=order)
                return self.js(200,data)
            except (ValueError,TypeError,OverflowError):return self.js(400,{'error':'无效的分页或筛选参数'})
        elif urlsplit(self.path).path=='/history-event':
            event=parse_qs(urlsplit(self.path).query).get('event',[''])[0];data=history.get(event)
            if data is None:return self.js(404,{'error':'历史事件不存在'})
            return self.js(200,data)
        elif urlsplit(self.path).path=='/prompt':
            key=parse_qs(urlsplit(self.path).query).get('mode',[None])[0]
            with lock:
                key=key or mode
                data=prompt_info(key) if key in MODES else None
            if data is None:self.js(400,{'error':'invalid mode'})
            else:self.js(200,data)
        elif self.path.startswith('/history-media/'):
            parts=self.path.split('/')
            path=history.media(*parts[2:]) if len(parts)==5 else None
            if path is None: self.send_error(404)
            else: self.reply(200,path.read_bytes(),'video/x-msvideo' if path.suffix=='.avi' else 'image/jpeg')
        elif self.path=='/status':
            with lock: result=dict(state)
            self.js(200,result)
        elif self.path=='/options':
            with lock: result={'selected':mode,'window':window,'resolution':resolution,'max_tiles':max_tiles,'region':region,'model_choice':model_choice,'input_choice':input_choice,'location_enabled':location_enabled,'options':[{'id':k,'label':v[0]} for k,v in MODES.items()],
                               'included':[v[0] for k,v in MODES.items() if k!='general'],
                               'custom':[{'id':k,**v} for k,v in custom_modes.items()]}
            self.js(200,result)
        elif self.path.startswith('/clip.jpg'):
            with lock: data=clip_image
            if data is None: self.send_error(404)
            else: self.reply(200,data,'image/jpeg')
        elif self.path=='/stream':
            self.send_response(200); self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame'); self.end_headers(); last=-1
            try:
                while True:
                    with lock:
                        lock.wait_for(lambda: live is not None and live_no!=last); data=live; last=live_no
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(data)).encode()+b'\r\n\r\n'+data+b'\r\n'); self.wfile.flush()
            except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError): pass
        else: self.send_error(404)
    def do_POST(self):
        global mode,version,clip_image,window,resolution,max_tiles,region,model_choice,input_choice,location_enabled
        if self.headers.get('Origin') not in (None,f'http://127.0.0.1:{PORT}',f'http://localhost:{PORT}'): return self.js(403,{'error':'origin'})
        if self.path=='/history-locate':
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=1024 or self.headers.get_content_type()!='application/json':raise ValueError()
                data=json.loads(self.rfile.read(n));event=data['event'];segment=data['segment'];frame=data['frame']
                if not isinstance(event,str) or not isinstance(segment,str) or type(frame) is not int:raise ValueError()
            except (ValueError,TypeError,KeyError):return self.js(400,{'error':'无效证据帧'})
            try:
                result=locate_history_frame(event,segment,frame)
                if result is None:return self.js(404,{'error':'证据帧不存在'})
                return self.js(200,result)
            except Exception as exc:return self.js(503,{'error':'LocateAnything 定位失败：'+type(exc).__name__})
        if self.path=='/custom-type-delete':
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=1024 or self.headers.get_content_type()!='application/json':raise ValueError()
                request=json.loads(self.rfile.read(n));key=request['id']
                if not isinstance(key,str) or not re.fullmatch(r'custom_[a-f0-9]{12}',key):raise ValueError()
            except (ValueError,TypeError,KeyError,AttributeError):return self.js(400,{'error':'无效的自定义类型'})
            try:
                with lock:
                    if key not in custom_modes:return self.js(404,{'error':'该自定义类型不存在'})
                    label=custom_modes[key]['label'];data=dict(custom_modes);data.pop(key)
                    save_custom_modes(data);custom_modes.pop(key);MODES.pop(key)
                    # Historical events retain their original labels and prompts.
                    prompt_overrides.pop(key,None);prompt_overrides.pop(key+':image',None)
                    if mode==key or mode=='general':
                        if mode==key:mode='general'
                        version+=1;clip_image=None
                        state.update(mode=mode,label=MODES[mode][0],model='waiting',result=None,presence=None,evidence=None,history_event=None);lock.notify_all()
            except OSError:return self.js(500,{'error':'无法删除自定义类型'})
            return self.js(200,{'deleted':key,'label':label,'selected':mode})
        if self.path=='/custom-type':
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=4096 or self.headers.get_content_type()!='application/json':raise ValueError()
                request=json.loads(self.rfile.read(n)); name=request['name']; description=request['description']
                if not isinstance(name,str) or not isinstance(description,str):raise ValueError()
                name=name.strip();description=description.strip()
                if not 0<len(name)<=30 or not 0<len(description)<=300:raise ValueError()
            except (ValueError,TypeError,KeyError,AttributeError):return self.js(400,{'error':'名称或描述无效'})
            try:
                with lock:
                    if any(name.casefold()==v[0].casefold() for v in MODES.values()):return self.js(409,{'error':'行为名称已存在'})
                    if len(custom_modes)>=30:return self.js(400,{'error':'自定义行为最多30种'})
                    key='custom_'+uuid.uuid4().hex[:12]; value={'label':name,'description':description}; data=dict(custom_modes);data[key]=value
                    save_custom_modes(data);custom_modes[key]=value;MODES[key]=(name,description)
                    if mode=='general':
                        version+=1;clip_image=None
                        state.update(model='waiting',result=None,presence=None,evidence=None,history_event=None);lock.notify_all()
            except OSError:return self.js(500,{'error':'无法保存自定义行为'})
            return self.js(201,{'id':key,'label':name,'description':description})
        if self.path=='/prompt':
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=32768 or self.headers.get_content_type()!='application/json':raise ValueError()
                request=json.loads(self.rfile.read(n)); key=request['mode']; reset=request.get('reset',False); body=request.get('text','')
                if key not in MODES or not isinstance(reset,bool) or (not reset and (not isinstance(body,str) or not 0<len(body.strip())<=6000)):raise ValueError()
            except (ValueError,TypeError,KeyError,AttributeError):return self.js(400,{'error':'invalid prompt'})
            try:
                with lock:
                    kind=request.get('kind') or resolve_input(key,input_choice)
                    if kind not in ('image','video'):return self.js(400,{'error':'invalid input kind'})
                    storekey=key+':image' if kind=='image' else key
                    old=prompt_info(key,kind)['full']; data=dict(prompt_overrides)
                    if reset:data.pop(storekey,None)
                    else:data[storekey]=body.strip()
                    if data!=prompt_overrides:
                        save_prompts(data); prompt_overrides.clear(); prompt_overrides.update(data)
                    info=prompt_info(key,kind)
                    if key==mode and kind==resolve_input(mode,input_choice) and old!=info['full']:
                        version+=1; clip_image=None
                        state.update(model='waiting',result=None,presence=None,evidence=None,history_event=None,prompt_custom=info['custom']); lock.notify_all()
            except OSError:return self.js(500,{'error':'cannot save prompt'})
            return self.js(200,info)
        if self.path=='/history-delete':
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=32768 or self.headers.get_content_type()!='application/json': raise ValueError()
                request=json.loads(self.rfile.read(n)); all_events=request.get('all',False); ids=request.get('ids',[])
                if not isinstance(all_events,bool) or not isinstance(ids,list) or len(ids)>1000 or not all(isinstance(x,str) for x in ids): raise ValueError()
                moved=history.delete(ids,all_events)
            except (ValueError,TypeError,AttributeError): return self.js(400,{'error':'invalid deletion request'})
            except OSError: return self.js(500,{'error':'could not move records'})
            return self.js(200,{'deleted':len(moved),'ids':moved})
        if self.path!='/select': return self.js(404,{'error':'not found'})
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<1024 or self.headers.get_content_type()!='application/json': raise ValueError()
            request=json.loads(self.rfile.read(n)); key=request['mode']; new_window=int(request.get('window',window)); new_resolution=int(request.get('resolution',resolution)); new_tiles=int(request.get('max_tiles',max_tiles));new_region=request.get('region',region);new_model=request.get('model_choice',model_choice);new_input=request.get('input_choice',input_choice);new_loc=False
            if key not in MODES or new_window not in (4,8,16) or new_resolution not in RESOLUTION_PROFILES or new_tiles not in TILE_OPTIONS or new_region not in REGIONS or new_model not in MODEL_OPTIONS or new_input not in INPUT_OPTIONS or not isinstance(new_loc,bool): raise ValueError()
        except (ValueError,TypeError,KeyError): return self.js(400,{'error':'invalid mode'})
        with lock:
            if key!=mode or new_window!=window or new_resolution!=resolution or new_tiles!=max_tiles or new_region!=region or new_model!=model_choice or new_input!=input_choice or new_loc!=location_enabled:
                if (new_resolution,new_tiles,new_window,new_region,new_model,new_input,new_loc)!=(resolution,max_tiles,window,region,model_choice,input_choice,location_enabled):
                    try:save_settings(new_resolution,new_tiles,new_window,new_region,new_model,new_input,new_loc)
                    except OSError:return self.js(500,{'error':'cannot save resolution'})
                mode=key; window=new_window; resolution=new_resolution; max_tiles=new_tiles;region=new_region;model_choice=new_model;input_choice=new_input;location_enabled=new_loc;version+=1; clip_image=None
                state.update(mode=key,label=MODES[key][0],window=window,resolution=resolution,max_tiles=max_tiles,region=region,model_choice=model_choice,input_choice=input_choice,input_kind=resolve_input(mode,input_choice),location_enabled=location_enabled,location_status=None,boxes=[],result=None,presence=None,evidence=None,inference_seconds=None,sample_count=None,clip_seconds=None,coverage_gap_seconds=None,used_resolution=None,input_size=None,total_tiles=None,tiles_per_frame=None,model='waiting'); lock.notify_all()
        self.js(200,{'mode':key})
    def log_message(self,*_): pass


if __name__=='__main__':
    for f in (capture,analyze): threading.Thread(target=f,daemon=True).start()
    print(f'Eagle video only: http://127.0.0.1:{PORT}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',PORT),Handler).serve_forever()
