import sys; sys.path.insert(0, r"D:/GlacierFind/Glacial-Lakes-Detection-CNN")
import geopandas as gpd, numpy as np, rasterio
from rasterio import features as rf
from src import config as C
from src.predict import basin_mosaic
rec=gpd.read_file(C.OUTPUTS/"lakes_recent.geojson")
pd_=gpd.read_file(C.ICIMOD_DIR/"pdgl"/"PDGLs.shp").to_crs(4326)
sus=["GL83991E28528N","GL84007E28545N","GL84104E28474N"]
ok=["GL84038E28551N","GL83816E28647N"]
rows=[]
for b in ["manang","khumbu","rolwaling"]:
    raw,tr,crs=basin_mosaic("recent",b); f=raw.astype(np.float32)
    ndwi=(f[1]-f[3])/(f[1]+f[3]+1); mndwi=(f[1]-f[4])/(f[1]+f[4]+1); slope=f[7]/100; b8=f[3]; b2=f[0]
    sub=rec[rec.basin==b].to_crs(crs)
    lab=rf.rasterize(((g,i+1) for i,g in enumerate(sub.geometry)),out_shape=ndwi.shape,transform=tr,fill=0,dtype=np.int32)
    from scipy import ndimage
    idx=np.arange(1,len(sub)+1)
    S=ndimage.median(slope,lab,idx); N=ndimage.mean(ndwi,lab,idx); M=ndimage.mean(mndwi,lab,idx); B8=ndimage.mean(b8,lab,idx); B2=ndimage.mean(b2,lab,idx)
    pdu=pd_.to_crs(crs)
    for i,(lid,g) in enumerate(zip(sub.lake_id,sub.geometry)):
        tag="PDGL" if pdu.intersects(g).any() else ("SUS" if lid in sus else ("ok?" if lid in ok else ""))
        rows.append((b,lid,tag,round(S[i],1),round(N[i],3),round(M[i],3),int(B8[i]),int(B2[i]), round(sub.area.iloc[i]/1e6,3)))
import pandas as pd
d=pd.DataFrame(rows,columns=["basin","id","tag","slope_med","ndwi","mndwi","B8","B2","km2"])
print(d[d.tag!=""].to_string(index=False))
print(d.describe().round(3))
print("share slope_med>15:", (d.slope_med>15).mean(), " ndwi<0:", (d.ndwi<0).mean())
d.to_csv(r"C:/Users/LOQ/AppData/Local/Temp/claude/s/575832973956/lakefeat.csv",index=False)
