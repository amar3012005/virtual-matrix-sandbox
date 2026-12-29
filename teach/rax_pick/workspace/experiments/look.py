import os,sys
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));sys.path[:0]=[R,R+"/code/pick_ball"]
import rob
from api.runtime import Context
from perception import *
if __name__=="__main__":
    with Context() as ctx:
        o=call(ctx,"g1_observe"); print(o["rgb_png"],o["step"],o["hands_pelvis"]); d,P,L,T=cloud(o)
        print(find_table(d,P)); print(find_ball(o))
