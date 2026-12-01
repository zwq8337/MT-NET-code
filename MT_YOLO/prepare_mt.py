"""Convert MT semantic masks to a reproducible five-class YOLO detection dataset.
Requires numpy, scipy, Pillow. Does not modify source; refuses nonempty output.
python prepare_mt.py --source SOURCE --output NEW_OUTPUT
"""
import argparse,csv,hashlib,json,random,shutil
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy import ndimage
from PIL import Image,ImageDraw,ImageFont

CLASSES=['Blowhole','Break','Crack','Fray','Uneven']
SPLITS=['train','val','test']

def csv_write(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--seed',type=int,default=2026)
    args=ap.parse_args();src=Path(args.source).resolve();out=Path(args.output).resolve()
    if src==out or src in out.parents:raise ValueError('Output must be outside source')
    if out.exists() and any(out.iterdir()):raise ValueError('Output must be empty')
    rows=[];excluded=[];small=[];hashes=defaultdict(list)
    for cat in CLASSES+['Free']:
        folder=src/('MT_'+cat)/'Imgs'
        if not folder.is_dir():raise ValueError(f'Missing {folder}')
        jpgs=sorted(folder.glob('*.jpg'))
        if {p.stem for p in jpgs}!={p.stem for p in folder.glob('*.png')}:
            raise ValueError(f'Image/mask pairing mismatch: {folder}')
        for p in jpgs:
            with Image.open(p) as im:rgb=np.asarray(im.convert('RGB'));w,h=im.size
            with Image.open(p.with_suffix('.png')) as im:a=np.asarray(im.convert('L'))
            if a.shape!=(h,w):raise ValueError(f'Size mismatch: {p}')
            lab,n=ndimage.label(a>=128,structure=np.ones((3,3),dtype=np.uint8))
            areas=np.bincount(lab.ravel());boxes=[]
            for i,s in enumerate(ndimage.find_objects(lab),1):
                y,x=s; box=[x.start,y.start,x.stop,y.stop]
                if areas[i]<5:
                    small.append(dict(source=str(p.relative_to(src)),component=i,area=int(areas[i]),box=str(box)))
                    continue
                boxes.append(box)
            if cat=='Free' and n:raise ValueError(f'Nonempty normal mask: {p}')
            if cat!='Free' and not boxes:
                excluded.append(dict(source=str(p.relative_to(src)),reason='Empty defect mask' if n==0 else 'No component >=5 pixels'))
                continue
            digest=hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest()
            row=dict(source=p,category=cat,cls=CLASSES.index(cat) if cat!='Free' else -1,
                     width=w,height=h,boxes=boxes,hash=digest,name='MT_'+cat+'__'+p.name)
            rows.append(row);hashes[digest].append(row)
    # Identical decoded images are inseparable across train/val/test.
    for group in hashes.values():
        if len({(r['category'],str(r['boxes'])) for r in group})>1:
            raise ValueError('Identical images have inconsistent labels: '+str([str(r['source']) for r in group]))
    rng=random.Random(args.seed)
    for cat in CLASSES+['Free']:
        groups=[g for g in hashes.values() if g[0]['category']==cat]
        n=sum(map(len,groups));targets=[round(n*.6),round(n*.2)];targets.append(n-sum(targets))
        rng.shuffle(groups);groups.sort(key=len,reverse=True);counts=[0,0,0]
        for g in groups:
            k=max(range(3),key=lambda k:targets[k]-counts[k])
            for r in g:r['split']=SPLITS[k]
            counts[k]+=len(g)
    out.mkdir(parents=True,exist_ok=True)
    for sp in SPLITS:
        for d in ['images','labels']:(out/d/sp).mkdir(parents=True,exist_ok=True)
    manifest=[];boxrows=[]
    for r in rows:
        sp=r['split'];name=r['name'];w=r['width'];h=r['height']
        dest=out/'images'/sp/name;shutil.copy2(r['source'],dest)
        lines=[]
        for x1,y1,x2,y2 in r['boxes']:
            vals=[(x1+x2)/(2*w),(y1+y2)/(2*h),(x2-x1)/w,(y2-y1)/h]
            lines.append(str(r['cls'])+' '+' '.join(f'{v:.10f}' for v in vals))
            boxrows.append(dict(image=name,split=sp,category=r['category'],xmin=x1,ymin=y1,xmax_exclusive=x2,ymax_exclusive=y2))
        (out/'labels'/sp/Path(name).with_suffix('.txt')).write_text('\n'.join(lines)+('\n' if lines else ''),encoding='utf-8')
        manifest.append(dict(source=str(r['source'].relative_to(src)),image=name,split=sp,category=r['category'],width=w,height=h,boxes=len(lines),pixel_sha256=r['hash']))
    yaml='# MT: five defect classes; Free images have empty labels.\npath: '+json.dumps(out.as_posix(),ensure_ascii=False)+'\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 5\nnames:\n'+''.join(f'  {i}: {c}\n' for i,c in enumerate(CLASSES))
    (out/'data.yaml').write_text(yaml,encoding='utf-8')
    csv_write(out/'split_manifest.csv',manifest,list(manifest[0]))
    csv_write(out/'bounding_boxes.csv',boxrows,list(boxrows[0]))
    csv_write(out/'excluded_images.csv',excluded,['source','reason'])
    csv_write(out/'ignored_tiny_components.csv',small,['source','component','area','box'])
    # Independently read the exported files and reconstruct coordinates.
    checked=0
    for r in rows:
        p=out/'images'/r['split']/r['name']
        assert p.read_bytes()==r['source'].read_bytes()
        ls=(out/'labels'/r['split']/Path(r['name']).with_suffix('.txt')).read_text().splitlines()
        assert len(ls)==len(r['boxes'])
        for line,expected in zip(ls,r['boxes']):
            v=line.split();assert len(v)==5 and int(v[0])==r['cls']
            cx,cy,bw,bh=map(float,v[1:]);assert all(np.isfinite([cx,cy,bw,bh]))
            assert 0< bw<=1 and 0<bh<=1 and 0<=cx<=1 and 0<=cy<=1
            got=np.array([cx-bw/2,cy-bh/2,cx+bw/2,cy+bh/2])*[r['width'],r['height'],r['width'],r['height']]
            assert np.allclose(got,expected,atol=1e-5,rtol=0);checked+=1
    assert all(len({r['split'] for r in g})==1 for g in hashes.values())
    summary={sp:{'images':sum(r['split']==sp for r in rows),'boxes':sum(len(r['boxes']) for r in rows if r['split']==sp),
                  'normal_images':sum(r['split']==sp and r['category']=='Free' for r in rows),
                  'categories':dict(Counter(r['category'] for r in rows if r['split']==sp))} for sp in SPLITS}
    report=dict(source=str(src),output=str(out),seed=args.seed,ratio=[.6,.2,.2],
                original_images=len(rows)+len(excluded),included_images=len(rows),excluded_images=excluded,
                classes=CLASSES,mask_threshold='>=128',connectivity=8,min_component_area=5,
                ignored_components=len(small),total_boxes=checked,split_summary=summary,
                exact_duplicate_groups=sum(len(g)>1 for g in hashes.values()),
                validation='Passed image integrity, label bounds, coordinate reconstruction, exact duplicate split checks',
                limitations='Custom stratified image split, not an official benchmark split. Specimen IDs unavailable; specimen independence and near-duplicate independence not established. Each mask component >=5 pixels is a box; disconnected parts are not instance annotated.')
    (out/'dataset_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    shutil.copy2(__file__,out/'prepare_mt.py')
    (out/'requirements_prepare.txt').write_text('numpy\nscipy\nPillow\n')
    # Audit-only previews: 4 per category, original image plus mask outline and box.
    canvas=Image.new('RGB',(1200,6*205),'white');draw=ImageDraw.Draw(canvas)
    try:font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14)
    except OSError:font=ImageFont.load_default()
    colors=['#e53935','#1976d2','#f0a000','#8e24aa','#00897b']
    for j,cat in enumerate(CLASSES+['Free']):
        choices=[r for r in rows if r['category']==cat]
        # Cover each split and include a multi-component case if available.
        selected=[next(r for r in choices if r['split']==s) for s in SPLITS]
        selected.append(max(choices,key=lambda r:len(r['boxes'])))
        for k,r in enumerate(selected):
            with Image.open(r['source']) as im:im=im.convert('RGB')
            m=np.array(Image.open(r['source'].with_suffix('.png')).convert('L'))>=128
            edge=m & ~ndimage.binary_erosion(m)
            arr=np.array(im);arr[edge]=[0,255,255];im=Image.fromarray(arr)
            dr=ImageDraw.Draw(im)
            for x1,y1,x2,y2 in r['boxes']:dr.rectangle((x1,y1,x2-1,y2-1),outline=colors[r['cls']],width=2)
            im.thumbnail((286,160));x=k*300;y=j*205
            canvas.paste(im,(x+(300-im.width)//2,y+40))
            draw.text((x+6,y+3),f'{cat} | {r["split"]} | boxes={len(r["boxes"])}',fill='black',font=font)
            draw.text((x+6,y+21),r['source'].stem,fill='black',font=font)
    canvas.save(out/'label_preview.jpg',quality=94)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
