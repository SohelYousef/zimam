from acquire import *
def sheet(names,dest='survey.jpg',w=310,cols=4):
 h=round(w*9/16)
 pic=np.zeros((((len(names)+cols-1)//cols)*(h+21),cols*w,3),np.uint8)
 for i,f in enumerate(names):
  im=cv2.resize(cv2.imread(str(f)),(w,h))
  r,c=divmod(i,cols);y=r*(h+21);x=c*w
  if f.with_suffix('.txt').exists():
   for l in f.with_suffix('.txt').read_text().splitlines():
    _,a,b,u,v=map(float,l.split());cv2.rectangle(im,(int((a-u/2)*w),int((b-v/2)*h)),(int((a+u/2)*w),int((b+v/2)*h)),(10,255,255),1)
  pic[y:y+h,x:x+w]=im;cv2.putText(pic,f.stem,(x+4,y+h+15),0,.45,(240,240,240),1,cv2.LINE_AA)
 cv2.imwrite(str(p/dest),pic)
if __name__=='__main__':sheet(sorted(out.glob('*.jpg')))
