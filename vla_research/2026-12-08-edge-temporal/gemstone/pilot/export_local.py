from pathlib import Path
from ultralytics import YOLO
import hashlib
root=Path(__file__).resolve().parent
p=root/'arzu_best.pt'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='ccb75cb66af0bf9c45e78f397c8cc3097da52a344de0a76b665298fd2e4fc06b', 'Wrong checkpoint'
m=YOLO(str(p))
assert m.names=={0:'victim'},m.names
out=m.export(format='onnx',imgsz=320,batch=1,opset=12,dynamic=False,simplify=False,half=False,nms=False,device='cpu')
print('ONNX_EXPORT',out)
