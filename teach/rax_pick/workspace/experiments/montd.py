import sys,cv2,numpy as np
d=sys.argv[2]; ims=[]
for n in sys.argv[3:]:
    im=cv2.imread(f"{d}/frame_{int(n):05d}.png"); cv2.putText(im,n,(5,30),0,1,(255,255,255),2); ims.append(im)
ims+=[ims[0]*0]*(-len(ims)%3); cv2.imwrite(sys.argv[1],np.vstack([np.hstack(ims[i:i+3]) for i in range(0,len(ims),3)]))
