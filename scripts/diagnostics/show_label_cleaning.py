import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D=r"D:/GlacierFind/data/patches/bhutan/"
fig,axs=plt.subplots(1,3,figsize=(18,6))
for k,t in enumerate(["bhutan_350000_3080000","bhutan_280000_3100000","bhutan_350000_3070000"]):
    r=np.load(D+t+"_raw.npy").astype(float); l=np.load(D+t+"_lab.npy"); c=np.load(D+t+"_labclean.npy")
    rgb=np.dstack([r[3],r[2],r[1]]); rgb=np.clip(rgb/np.percentile(rgb,99),0,1)
    o=rgb.copy(); o[l==1]=[0,.9,1]; o[(c==255)&(l==0)]=[1,.85,0]; axs[k].imshow(o); axs[k].set_title(t+": cyan labelled, yellow = newly ignored")
plt.tight_layout(); plt.savefig(r"C:/Users/LOQ/AppData/Local/Temp/claude/s/575832973956/cl.png",dpi=55)
