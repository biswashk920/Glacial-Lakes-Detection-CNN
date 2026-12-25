import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D=r"D:/GlacierFind/data/patches/bhutan/"
idx=sorted(json.load(open(D+"index.json")), key=lambda r:-r["lake_px"])
fig,axs=plt.subplots(2,3,figsize=(15,10))
for k,r in enumerate([idx[0], idx[5], idx[20]]):
    raw=np.load(D+r["tile"]+"_raw.npy").astype(float); lab=np.load(D+r["tile"]+"_lab.npy")
    rgb=np.dstack([raw[3],raw[2],raw[1]]); rgb=np.clip(rgb/np.percentile(rgb,99),0,1)
    axs[0,k].imshow(rgb); axs[0,k].set_title(r["tile"])
    ov=rgb.copy(); ov[lab==1]=[1,0,1]; ov[lab==255]*=0.4
    axs[1,k].imshow(ov); axs[1,k].set_title("labels (magenta), ignore (dark)")
plt.tight_layout(); plt.savefig(r"C:/Users/LOQ/AppData/Local/Temp/claude/s/575832973956/scratchpad/lab.png",dpi=60)
