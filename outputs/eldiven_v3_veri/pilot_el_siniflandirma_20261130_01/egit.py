"""Build a balanced hand-crop dataset and train the two-class pilot."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

NAMES = ("gloves","no_gloves")
SIZE = 160
CONTEXT = .12
SEED = 42
EPOCHS = 12

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_bytes())

def write(path,data):
    with path.open('x',encoding='utf8') as out:
        json.dump(data,out,indent=2)
        out.write('\n')

def hand_chip(image, rect, margin=0):
    x1,y1,x2,y2=rect
    dx,dy=(x2-x1)*margin,(y2-y1)*margin
    x1,y1=max(0,math.floor(x1-dx)),max(0,math.floor(y1-dy))
    x2,y2=min(image.width,math.ceil(x2+dx)),min(image.height,math.ceil(y2+dy))
    if x1>=x2 or y1>=y2: raise ValueError(f'Empty hand crop: {(x1,y1,x2,y2)}')
    return ImageOps.pad(image.crop((x1,y1,x2,y2)),(SIZE,SIZE),method=Image.Resampling.BILINEAR,
                        color=(114,114,114))

def build(source, root, run):
    original=source/'veri_kaydi.json'
    manifest=read(original)
    assert tuple(read(source/'data.yaml')['names'])==NAMES
    held_out={row['sha256'] for path in (root/'test_sessions').glob('*/session.json')
              for row in read(path)['records']}
    seen=defaultdict(set)
    crops=[]
    source_counts=Counter()
    image_counts=Counter()
    for record in manifest['records']:
        photo,label=source/record['image'],source/record['label']
        split=Path(record['image']).parts[1]
        assert split in ('train','val') and Path(record['label']).parts[1]==split
        assert sha(photo)==record['sha256'] and sha(label)==record['label_sha256']
        assert record['sha256'] not in held_out
        seen[split].add(record['sha256'])
        image_counts[split]+=1
        with Image.open(photo) as opened:
            picture=ImageOps.exif_transpose(opened).convert('RGB')
        for i,line in enumerate(label.read_text(encoding='utf8').splitlines(),1):
            if not line.strip(): continue
            name,*xywh=line.split()
            assert name in ('0','1') and len(xywh)==4
            x,y,w,h=map(float,xywh)
            assert all(math.isfinite(n) and 0<=n<=1 for n in (x,y,w,h)) and w>0 and h>0
            rect=((x-w/2)*picture.width,(y-h/2)*picture.height,
                  (x+w/2)*picture.width,(y+h/2)*picture.height)
            chip=hand_chip(picture,rect,CONTEXT)
            payload=io.BytesIO()
            chip.save(payload,format='PNG')
            encoded=payload.getvalue()
            hash_=hashlib.sha256(encoded).hexdigest()
            cls=NAMES[int(name)]
            source_counts[split,cls]+=1
            crops.append((split,cls,hash_,record,i,encoded))
    assert seen['train'].isdisjoint(seen['val']) and image_counts==manifest['split_counts']
    classes_by_crop=defaultdict(set)
    for _,cls,digest,*_ in crops:
        classes_by_crop[digest].add(cls)
    val_digests={digest for split,_,digest,*_ in crops if split=='val'}
    deduplicated=defaultdict(list)
    used=set()
    removals=Counter()
    # Retain recent manually curated records ahead of the older source data.
    crops.sort(key=lambda row:(row[0]!='val',row[3]['source']=='v2'))
    for split,cls,digest,record,i,encoded in crops:
        if len(classes_by_crop[digest])>1:
            removals['conflicting_class_for_identical_crop']+=1
        elif split=='train' and digest in val_digests:
            removals['crop_also_present_in_validation']+=1
        elif digest in used:
            removals['identical_crop']+=1
        else:
            deduplicated[split,cls].append((digest,record,i,encoded))
            used.add(digest)
    balanced=min(len(deduplicated['train',name]) for name in NAMES)
    assert balanced>0
    rng=random.Random(SEED)
    for name in NAMES:
        choices=deduplicated['train',name]
        recent=[row for row in choices if row[1]['source']!='v2']
        older=[row for row in choices if row[1]['source']=='v2']
        assert len(recent)<=balanced
        deduplicated['train',name]=recent+rng.sample(older,balanced-len(recent))
    data=run/'veri'
    counts={}
    saved=[]
    for split in ('train','val'):
        counts[split]={}
        for name in NAMES:
            folder=data/split/name
            folder.mkdir(parents=True)
            selected=deduplicated[split,name]
            counts[split][name]=len(selected)
            for digest,row,i,encoded in selected:
                path=folder/f'{Path(row["image"]).stem}_{i:02d}_{digest[:8]}.png'
                with path.open('xb') as f:
                    f.write(encoded)
                assert sha(path)==digest
                saved.append({'crop':path.relative_to(data).as_posix(),'sha256':digest,
                              'source_image':row['image'],'source_image_sha256':row['sha256'],
                              'label_row':i,'source_kind':row['source']})
    write(data/'veri_kaydi.json',{'source_manifest_sha256':sha(original),'seed':SEED,
                                'size':SIZE,'margin':CONTEXT,'held_out_image_hashes_checked':len(held_out),
                                'source_counts':{f'{a}/{b}':n for (a,b),n in source_counts.items()},
                                'excluded_duplicates':removals,'counts':counts,'records':saved})
    print('Dengeli veri dogrulandi:',counts,'ayrilan kamera goruntuleri:',len(held_out),flush=True)
    return data

def main():
    repo, root, run=map(Path,sys.argv[1:])
    data=build(root/'pilot_v4_20261130_01'/'veri',root,run)
    import torch
    import ultralytics.utils
    from ultralytics import YOLO

    assert torch.cuda.is_available()
    ultralytics.utils.WEIGHTS_DIR=repo/'models'
    initial=ultralytics.utils.WEIGHTS_DIR/'yolo26n.pt'
    assert initial.is_file()
    model=YOLO('yolo26n-cls.yaml',task='classify')
    model.train(data=str(data),pretrained=str(initial),project=str(run),name='egitim',
                imgsz=SIZE,epochs=EPOCHS,batch=16,device='0',workers=0,seed=SEED,
                scale=.10,fliplr=.5,flipud=0,auto_augment=None,erasing=0,
                optimizer='AdamW',lr0=.001,deterministic=True,plots=True,exist_ok=False)
    best=run/'egitim'/'weights'/'best.pt'
    with (run/'egitim'/'results.csv').open(newline='') as f:
        epochs=[int(row['epoch']) for row in csv.DictReader(f)]
    assert epochs==list(range(1,EPOCHS+1)) and model.names==dict(enumerate(NAMES))
    write(run/'siniflandirici.json',{'weights':best.relative_to(run).as_posix(),'weights_sha256':sha(best),
                                    'initial_weights_sha256':sha(initial),'epochs':EPOCHS,'names':list(NAMES),
                                    'dataset_manifest_sha256':sha(data/'veri_kaydi.json')})
    print('Siniflandirici egitimi tamamlandi.',flush=True)

if __name__=='__main__':
    main()

