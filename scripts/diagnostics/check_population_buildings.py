import rasterio
from rasterio.transform import rowcol
P=rasterio.open(r"D:/GlacierFind/data/ancillary/khumbu/pop.tif"); B=rasterio.open(r"D:/GlacierFind/data/ancillary/khumbu/buildings.tif")
p=P.read(1); b=B.read(1)
for n,lon,lat in [("Namche",86.714,27.805),("Phakding",86.712,27.740),("Dingboche",86.831,27.892),("Thame",86.652,27.833)]:
    r,c=rowcol(P.transform,lon,lat); print(n, "pop", int(p[r-11:r+12,c-11:c+12].sum()), "bldg", int(b[r-11:r+12,c-11:c+12].sum()))
print("khumbu total pop", int(p.sum()), "bldg", int(b.sum()))
