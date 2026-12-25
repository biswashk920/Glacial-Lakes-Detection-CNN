import sys; sys.path.insert(0, r"D:/GlacierFind/Glacial-Lakes-Detection-CNN")
import geopandas as gpd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from src import config as C
from src.figures import crop
haz=gpd.read_file(C.OUTPUTS/"lakes_hazard.geojson"); rec=gpd.read_file(C.OUTPUTS/"lakes_recent.geojson")
ids=["GL83991E28528N","GL84007E28545N","GL84038E28551N","GL84104E28474N","GL83816E28647N"]
fig,axs=plt.subplots(1,len(ids),figsize=(4*len(ids),4.4))
for ax,i in zip(axs,ids):
    r=haz[haz.lake_id==i].iloc[0]; pt=gpd.GeoSeries.from_xy([r.lon],[r.lat],crs=4326).to_crs(32644).iloc[0]
    rgb,ext,crs=crop("recent","manang",pt.x,pt.y,1500); ax.imshow(rgb,extent=ext)
    rec.to_crs(crs).boundary.plot(ax=ax,color="cyan",lw=1); ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.set_title(f"{i}\n{r.area_km2:.2f} km2 elev {r.elev_m:.0f}",fontsize=9); ax.axis("off")
plt.tight_layout(); plt.savefig(r"C:/Users/LOQ/AppData/Local/Temp/claude/s/575832973956/sus.png",dpi=60)
