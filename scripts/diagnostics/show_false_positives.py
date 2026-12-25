import sys; sys.path.insert(0, r"D:/GlacierFind/Glacial-Lakes-Detection-CNN")
import numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from src import config as C
from src.train import build_model, load_split, predict_array
from src.features import make_features
dev=torch.device("cuda"); m=build_model(False).to(dev); m.load_state_dict(torch.load(C.MODELS/"unet_mnv2.pth",map_location=dev,weights_only=True))
tiles,raws,labs=load_split("val")
stats=[]
for t,r,l in zip(tiles,raws,labs):
    p=predict_array(m,make_features(r),dev)>0.5; v=l!=255
    stats.append(((p&(l==0)&v).sum(), t["tile"]))
stats.sort(reverse=True); print(stats[:5])
fig,axs=plt.subplots(2,3,figsize=(18,12))
for k,(fp,name) in enumerate(stats[:3]):
    i=[t["tile"] for t in tiles].index(name); r,l=raws[i],labs[i]
    p=predict_array(m,make_features(r),dev)>0.5
    rgb=np.dstack([r[3],r[2],r[1]]).astype(float); rgb=np.clip(rgb/np.percentile(rgb,99),0,1)
    axs[0,k].imshow(rgb); axs[0,k].set_title(name)
    o=rgb.copy(); o[p&(l==1)]=[0,.9,1]; o[p&(l==0)]=[1,.2,.6]; o[~p&(l==1)]=[1,.85,0]; o[l==255]*=.4
    axs[1,k].imshow(o); axs[1,k].set_title(f"FP px {fp}")
plt.tight_layout(); plt.savefig(r"C:/Users/LOQ/AppData/Local/Temp/claude/s/575832973956/fp.png",dpi=55)
