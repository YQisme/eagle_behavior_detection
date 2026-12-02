"""Local event evidence store. Only model-positive clips are retained."""
import json
import os
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import cv2

ID_RE=re.compile(r'[0-9]{14}_[0-9a-f]{10}')
MEDIA_RE=re.compile(r'preview\.jpg|clip\.avi|frame_[0-9]{3}\.jpg')
EVENT_GAP_SECONDS=8.0


class EventHistory:
    def __init__(self,root):
        self.root=Path(root); self.root.mkdir(parents=True,exist_ok=True)
        self.lock=threading.RLock(); self.active=None
        self._summary_lock=threading.Lock(); self._summary_cache={}

    def _read(self,event):
        return json.loads((self.root/event/'event.json').read_text(encoding='utf-8'))

    def _write(self,event,record):
        target=self.root/event/'event.json'; tmp=target.with_suffix('.tmp')
        tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8'); os.replace(tmp,target)

    def _segment(self,event,index,frames,preview,fps):
        seg=f'{index:04d}'; folder=self.root/event/seg; folder.mkdir(exist_ok=False)
        (folder/'preview.jpg').write_bytes(preview)
        height,width=frames[0].shape[:2]; scale=min(1.,1280/max(width,height))
        w=max(2,int(width*scale)//2*2); h=max(2,int(height*scale)//2*2)
        writer=cv2.VideoWriter(str(folder/'clip.avi'),cv2.VideoWriter_fourcc(*'MJPG'),fps,(w,h))
        available=writer.isOpened()
        try:
            for i,frame in enumerate(frames):
                small=cv2.resize(frame,(w,h),interpolation=cv2.INTER_AREA)
                ok,buf=cv2.imencode('.jpg',small,[cv2.IMWRITE_JPEG_QUALITY,88])
                if not ok: raise RuntimeError('History JPEG encode failed')
                (folder/f'frame_{i:03d}.jpg').write_bytes(buf.tobytes())
                if available: writer.write(small)
        finally: writer.release()
        return {'id':seg,'frames':len(frames),'fps':fps,'video':available}

    def record(self,result,mode,label,evidence,frames,preview,clip_start,clip_end,fps,prompt=None,location_query=None):
        if result!='anomaly':
            with self.lock:
                if self.active:
                    try:
                        last=self._read(self.active)
                        if last['mode']!=mode or last.get('prompt')!=prompt or clip_end-last['last_seen']>EVENT_GAP_SECONDS:
                            self.active=None
                    except (OSError,ValueError,KeyError):self.active=None
            return None
        with self.lock:
            event=None; record=None
            if self.active:
                candidate=self._read(self.active)
                if candidate['mode']==mode and candidate.get('prompt')==prompt and clip_start<=candidate['last_seen']+EVENT_GAP_SECONDS:
                    event=self.active; record=candidate
            if event is None:
                event=datetime.fromtimestamp(clip_start).strftime('%Y%m%d%H%M%S')+'_'+uuid.uuid4().hex[:10]
                (self.root/event).mkdir(exist_ok=False)
                record={'id':event,'mode':mode,'label':label,'result':'suspected_anomaly','first_seen':clip_start,
                        'last_seen':clip_end,'detections':0,'first_evidence':evidence,'last_evidence':evidence,'segments':[], 'prompt':prompt,'location_query':location_query}
            record['last_seen']=clip_end; record['last_evidence']=evidence; record['detections']+=1
            last_saved=record['segments'][-1]['end'] if record['segments'] else None
            if last_saved is None or clip_end-last_saved>=max(2.,(clip_end-clip_start)*.75):
                s=self._segment(event,len(record['segments'])+1,frames,preview,fps)
                s.update(start=clip_start,end=clip_end,evidence=evidence); record['segments'].append(s)
            self._write(event,record); self.active=event
            return event

    def list(self,limit=100):
        with self.lock:
            rows=[]
            for path in sorted(self.root.iterdir(),reverse=True):
                if not path.is_dir() or not ID_RE.fullmatch(path.name): continue
                try: rows.append(self._read(path.name))
                except (OSError,ValueError): continue
                if len(rows)>=limit: break
            return rows

    def get(self,event):
        if not isinstance(event,str) or not ID_RE.fullmatch(event):return None
        with self.lock:
            try:return self._read(event)
            except (OSError,ValueError):return None

    def page(self,page=1,size=20,label='',start='',end='',query='',order='newest'):
        """Enumerate compact event summaries; only re-read changed metadata files."""
        if size not in (20,50,100) or page<1 or order not in ('newest','oldest'):raise ValueError('Invalid page')
        for value in (start,end):
            if value and not re.fullmatch(r'\d{4}-\d{2}-\d{2}',value):raise ValueError('Invalid date')
            if value:datetime.strptime(value,'%Y-%m-%d')
        if start and end and start>end:raise ValueError('Invalid date range')
        needle=query.strip().casefold(); rows=[]; labels=set()
        with self._summary_lock:
            seen=set()
            for folder in self.root.iterdir():
                event=folder.name
                if not ID_RE.fullmatch(event) or not folder.is_dir():continue
                try:
                    stat=(folder/'event.json').stat(); stamp=(stat.st_mtime_ns,stat.st_size)
                    cached=self._summary_cache.get(event)
                    if cached is None or cached[0]!=stamp:
                        r=self._read(event)
                        first=str(r.get('first_evidence') or '');last=str(r.get('last_evidence') or '')
                        title=str(r.get('label') or r.get('mode') or '未分类'); first_seen=float(r['first_seen'])
                        if not isinstance(r.get('segments'),list):continue
                        summary={'id':event,'label':title,'first_seen':first_seen,'last_seen':float(r.get('last_seen',first_seen)),
                                 'detections':int(r.get('detections',0)),'segment_count':len(r['segments']),
                                 'first_evidence':first[:240]+('…' if len(first)>240 else '')}
                        cached=(stamp,summary,(title+' '+first+' '+last).casefold(),datetime.fromtimestamp(first_seen).strftime('%Y-%m-%d'))
                        self._summary_cache[event]=cached
                    seen.add(event); _,summary,searchable,day=cached; labels.add(summary['label'])
                    if label and summary['label']!=label:continue
                    if start and day<start or end and day>end:continue
                    if needle and needle not in searchable:continue
                    rows.append(summary)
                except (OSError,ValueError,TypeError,KeyError,OverflowError):continue
            self._summary_cache={key:value for key,value in self._summary_cache.items() if key in seen}
            total_all=len(seen)
        rows.sort(key=lambda r:(r['first_seen'],r['id']),reverse=order=='newest')
        total=len(rows); pages=max(1,(total+size-1)//size); page=min(page,pages)
        return {'records':rows[(page-1)*size:page*size],'total':total,'total_all':total_all,'page':page,
                'page_size':size,'pages':pages,'labels':sorted(labels)}

    def media(self,event,segment,name):
        if not ID_RE.fullmatch(event) or not re.fullmatch(r'[0-9]{4}',segment) or not MEDIA_RE.fullmatch(name):return None
        base=self.root.resolve(); path=(base/event/segment/name).resolve()
        if base not in path.parents or not path.is_file():return None
        return path

    def evidence_frame(self,event,segment,frame):
        if not isinstance(frame,int) or not 0<=frame<=999:return None
        with self.lock:
            path=self.media(event,segment,f'frame_{frame:03d}.jpg')
            if path is None:return None
            record=self._read(event)
            return record,path,path.read_bytes()

    def location_cache(self,event,segment,frame,query,result=None):
        with self.lock:
            path=self.media(event,segment,f'frame_{frame:03d}.jpg')
            if path is None:return None
            cache=path.with_name(f'location_{frame:03d}.json')
            if result is None:
                try:
                    data=json.loads(cache.read_text(encoding='utf-8'))
                    return data['result'] if data.get('query')==query else None
                except (OSError,ValueError,KeyError):return None
            tmp=cache.with_suffix('.tmp')
            tmp.write_text(json.dumps({'query':query,'result':result},ensure_ascii=False),encoding='utf-8')
            os.replace(tmp,cache)
            return result

    def delete(self,ids=None,all_events=False):
        """Move record folders into a local recycle directory, not permanent deletion."""
        with self.lock:
            base=self.root.resolve()
            trash=base/'.trash'; trash.mkdir(exist_ok=True)
            if trash.is_symlink() or trash.resolve().parent!=base:
                raise RuntimeError('Invalid recycle directory')
            targets=[p.name for p in base.iterdir() if p.is_dir() and ID_RE.fullmatch(p.name)] if all_events else list(dict.fromkeys(ids or []))
            moved=[]
            for event in targets:
                if not isinstance(event,str) or not ID_RE.fullmatch(event): continue
                source=base/event; destination=trash/event
                if not source.is_dir() or source.is_symlink() or source.resolve().parent!=base:continue
                if destination.exists(): destination=trash/(event+'_'+uuid.uuid4().hex[:6])
                if destination.parent.resolve()!=trash.resolve():raise RuntimeError('Invalid recycle destination')
                os.replace(source,destination)
                if self.active==event:self.active=None
                moved.append(event)
            return moved
