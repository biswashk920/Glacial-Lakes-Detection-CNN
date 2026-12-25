import numpy as np, rasterio, geopandas as gpd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from rasterio.warp import reproject, Resampling
from rasterio import features as rf
tile=r"D:/GlacierFind/data/imagery/recent/bhutan/bhutan_230000_3110000.tif"
s=rasterio.open(tile); raw=s.read().astype(float); tr=s.transform; crs=s.crs
orig=rasterio.open(r"D:/ML_Learn/Deep learning/wb_fcc_bhu_all.tif")
o=np.zeros((3,1000,1000),np.uint8)
for b in range(3):
    reproject(rasterio.band(orig,b+1), o[b], dst_transform=tr, dst_crs=crs, resampling=Resampling.nearest)
lakes=gpd.read_file(r"D:/GlacierFind/Glacial-Lakes-Detection-CNN/train_lakes.shp").to_crs(crs)
lakes["geometry"]=lakes.buffer(0)
fig,ax=plt.subplots(1,2,figsize=(14,7))
rgb=np.dstack([raw[3],raw[2],raw[1]]); rgb=np.clip(rgb/np.percentile(rgb,99),0,1)
ext=(tr[2],tr[2]+1e4,tr[5]-1e4,tr[5])
ax[0].imshow(rgb,extent=ext); ax[0].set_title("GEE S2 2023-24")
ax[1].imshow(np.moveaxis(o,0,-1),extent=ext); ax[1].set_title("original wb_fcc_bhu_all")
for a in ax:
    lakes.boundary.plot(ax=a,color="magenta",lw=1); a.set_xlim(ext[0],ext[1]); a.set_ylim(ext[2],ext[3])
plt.tight_layout(); plt.savefig(r"C:/Users/LOQ/AppData/Local/Temp/claude/s/575832973956/align.png",dpi=60)
sub=lakes[lakes.intersects(__import__('shapely').geometry.box(ext[0],ext[2],ext[1],ext[3]))]
print(sub.drop(columns='geometry').to_string()); print(sub.area/1e6)
