"""Eagle2-2B, original BF16 weights, Windows SDPA compatibility."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(ROOT / '.hf-cache'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import torch
from PIL import Image, ImageOps
from transformers import AutoConfig, AutoProcessor
from transformers.dynamic_module_utils import get_class_from_dynamic_module


class EagleSmall:
    def __init__(self):
        path=ROOT/'models'/'Eagle2-2B'
        from transformers import image_utils
        if not hasattr(image_utils,'VideoInput'):
            from transformers import video_utils
            image_utils.VideoInput=video_utils.VideoInput
        self.processor=AutoProcessor.from_pretrained(str(path),trust_remote_code=True,local_files_only=True,use_fast=True)
        self.processor.tokenizer.padding_side='left'
        config=AutoConfig.from_pretrained(str(path),trust_remote_code=True,local_files_only=True)
        config._attn_implementation='sdpa'
        config.vision_config._attn_implementation='sdpa'
        config.text_config._attn_implementation='sdpa'
        cls=get_class_from_dynamic_module(config.auto_map['AutoModel'],str(path),local_files_only=True)
        module=sys.modules[cls.__module__]; original=module.SiglipVisionModel
        class SdpaVision(original):
            def __init__(self,c,*args,**kwargs):
                c._attn_implementation='sdpa'; super().__init__(c,*args,**kwargs)
        module.SiglipVisionModel=SdpaVision
        self.model=cls.from_pretrained(str(path),config=config,local_files_only=True,torch_dtype=torch.bfloat16,
                                       low_cpu_mem_usage=True,device_map={'':'cuda:0'}).eval()

    @torch.inference_mode()
    def ask(self,images,question,max_tokens=32):
        content=[]
        for im in images:
            im=im.convert('RGB').copy(); im.thumbnail((448,448),Image.Resampling.LANCZOS)
            # A single square tile retains the available pixels without making
            # extra overlapping tiles from a narrow crop that was already resized.
            im=ImageOps.pad(im,(448,448),method=Image.Resampling.LANCZOS,color=(128,128,128))
            content.append({'type':'image','image':im})
        content.append({'type':'text','text':question})
        messages=[{'role':'user','content':content}]
        text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        imgs,videos=self.processor.process_vision_info(messages)
        inputs=self.processor(text=[text],images=imgs,videos=videos,return_tensors='pt',padding=True).to('cuda:0')
        if 'pixel_values' in inputs: inputs['pixel_values']=inputs['pixel_values'].to(torch.bfloat16)
        output=self.model.generate(**inputs,max_new_tokens=max_tokens,do_sample=False)
        return self.processor.batch_decode(output,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]

    @torch.inference_mode()
    def ask_image(self, im, question, max_tokens=48, max_tiles=6, max_side=1920):
        im=im.convert('RGB').copy();im.thumbnail((max_side,max_side),Image.Resampling.LANCZOS)
        messages=[{'role':'user','content':[{'type':'image','image':im},{'type':'text','text':question}]}]
        text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        imgs,vid=self.processor.process_vision_info(messages)
        x=self.processor(text=[text],images=imgs,videos=vid,return_tensors='pt',padding=True,images_kwargs={'max_dynamic_tiles':max_tiles,'use_thumbnail':False}).to('cuda:0')
        x['pixel_values']=x['pixel_values'].to(torch.bfloat16)
        self.last_video_info={'frame_sizes':[list(im.size)],'total_tiles':int(x['pixel_values'].shape[0]),'tile_size':list(x['pixel_values'].shape[-2:])}
        y=self.model.generate(**x,max_new_tokens=max_tokens,do_sample=False)
        return self.processor.batch_decode(y,skip_special_tokens=True)[0]

    @torch.inference_mode()
    def ask_video(self, frames, question, fps=1.0, max_tokens=64, max_tiles=2, max_side=896):
        # Native Eagle video interface: all sampled frames form one ordered clip.
        images=[]
        for im in frames:
            im=im.convert('RGB').copy()
            im.thumbnail((max_side,max_side),Image.Resampling.LANCZOS)
            images.append(im)
        messages=[{'role':'user','content':[{'type':'video','video':images,'fps':fps},
                                            {'type':'text','text':question}]}]
        text=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        imgs,videos,video_kwargs=self.processor.process_vision_info(messages,return_video_kwargs=True)
        video_kwargs.update(fps=[float(fps)],timestamps=[[i/fps for i in range(len(videos[0]))]],
                            max_dynamic_tiles=max_tiles,use_thumbnail=False)
        inputs=self.processor(text=[text],images=imgs,videos=videos,return_tensors='pt',padding=True,
                              videos_kwargs=video_kwargs).to('cuda:0')
        if 'pixel_values' in inputs: inputs['pixel_values']=inputs['pixel_values'].to(torch.bfloat16)
        self.last_video_info={'frame_sizes':[list(im.size) for im in images],
                              'total_tiles':int(inputs['pixel_values'].shape[0]) if 'pixel_values' in inputs else 0,
                              'tile_size':list(inputs['pixel_values'].shape[-2:]) if 'pixel_values' in inputs else []}
        outputs=self.model.generate(**inputs,max_new_tokens=max_tokens,do_sample=False)
        return self.processor.batch_decode(outputs,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
