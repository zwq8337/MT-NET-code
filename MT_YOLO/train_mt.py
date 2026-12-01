"""Run with the SAME custom Ultralytics environment used for YOLO26n/MT-NET.
Example: python train_mt.py --model D:/project/yolo26n.yaml --name MT_YOLO26n
The architecture YAML must explicitly select the intended n scale.
"""
from pathlib import Path
import argparse
import json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,help='Model architecture YAML (not a trained .pt)')
    p.add_argument('--name',required=True)
    p.add_argument('--data-dir',default=str(Path(__file__).resolve().parent))
    p.add_argument('--device',default='0');p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--optimizer',default='MuSGD');p.add_argument('--epochs',type=int,default=300)
    p.add_argument('--batch',type=int,default=4)
    a=p.parse_args()
    root=Path(a.data_dir).resolve();model_path=Path(a.model).resolve()
    if not model_path.is_file() or model_path.suffix.lower() not in ('.yaml','.yml'):
        raise ValueError('Provide an existing architecture YAML; weights are not loaded by this script.')
    for s in ['train','val','test']:
        if not (root/'images'/s).is_dir():raise FileNotFoundError(root/'images'/s)
    # Portable copy: original data.yaml and its preparation record remain unchanged.
    data=root/'data_runtime.yaml'
    data.write_text('path: '+json.dumps(root.as_posix(),ensure_ascii=False)+'\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 5\nnames:\n  0: Blowhole\n  1: Break\n  2: Crack\n  3: Fray\n  4: Uneven\n',encoding='utf-8')
    from ultralytics import YOLO
    model=YOLO(str(model_path))
    model.train(data=str(data),imgsz=640,epochs=a.epochs,batch=a.batch,
                cache=False,close_mosaic=0,workers=4,device=a.device,
                optimizer=a.optimizer,patience=50,amp=True,cos_lr=False,
                pretrained=False,seed=a.seed,deterministic=True,
                save_period=-1,project='train_MT',name=a.name)

if __name__=='__main__':main()
