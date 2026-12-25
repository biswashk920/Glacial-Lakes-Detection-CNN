import rasterio, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
s=rasterio.open(r"D:/GlacierFind/data/ancillary/khumbu/glacier.tif"); g=s.read(1)
e=rasterio.open(r"D:/GlacierFind/data/ancillary/khumbu/elev90.tif")
b=s.bounds; fig,ax=plt.subplots(figsize=(8,7)); ax.imshow(g,extent=(b.left,b.right,b.bottom,b.top),cmap="Blues")
ax.plot(86.925,27.898,"r*",ms=14); ax.plot(86.476,27.861,"m*"); ax.set_title("GLIMS glacier mask khumbu"); plt.savefig(r"C:/Users/LOQ/AppData/Local/Temp/claude/s/575832973956/scratchpad/glac.png",dpi=70)
print("ok")
