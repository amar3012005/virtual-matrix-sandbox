import sys,cv2,os
import numpy as np
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ims=[]
for n in sys.argv[2:]:
    im=cv2.imread(f"{R}/frames/frame_{int(n):05d}.png"); cv2.putText(im,n,(5,30),0,1,(255,255,255),2); ims.append(im)
c=3; ims+= [np.zeros_like(ims[0])]*(-len(ims)%c)
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(ims[i:i+c]) for i in range(0,len(ims),c)]))
