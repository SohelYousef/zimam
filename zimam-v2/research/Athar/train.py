"""Training settings used for Athar on private local data.
Usage: python train.py DATA_DIR TRUSTED_LOCAL_WEIGHTS EPOCHS NAME LEARNING_RATE
DATA_DIR contains sar.yaml and your annotated person/animal examples.
A02 used the A01 checkpoint, 7 epochs, and a learning rate of 0.00027.
Training requires a CUDA-enabled PyTorch build. Never use untrusted weights.
"""
from pathlib import Path
import sys,os,time
os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false',YOLO_VERBOSE='False',OMP_NUM_THREADS='3',MKL_NUM_THREADS='3')
from ultralytics import YOLO
import torch
def main(data,weights,epochs,run,lr):
    if not Path(weights).is_file():
        raise ValueError("Provide trusted local weights")

    assert torch.cuda.is_available()
    torch.set_num_threads(3)
    print(torch.cuda.get_device_name(),weights,time.ctime())
    model=YOLO(weights)
    print('classes',model.names)
    model.add_callback('on_fit_epoch_end',lambda t:print(time.ctime(),int(t.epoch)+1,t.metrics,flush=True))
    model.train(data=str(Path(data,'sar.yaml').resolve()),project=str(Path('runs').resolve()),name=run,seed=301,device=0,batch=8,
        epochs=int(epochs),imgsz=640,workers=0,amp=True,cache=False,plots=False,verbose=False,optimizer='AdamW',
        lr0=float(lr),lrf=.14,warmup_epochs=.6,patience=12,cos_lr=True,close_mosaic=2,
        mosaic=.32,scale=.24,translate=.1,degrees=14,flipud=.40,fliplr=.5,save=True,pretrained=True,deterministic=False)
if __name__=='__main__':main(*sys.argv[1:])
