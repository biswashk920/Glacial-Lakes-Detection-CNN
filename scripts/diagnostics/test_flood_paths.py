import sys; sys.path.insert(0, r"D:/GlacierFind/Glacial-Lakes-Detection-CNN")
from src import hazard as H
for name, b, lon, lat in [("Imja","khumbu",86.925,27.898), ("Tsho Rolpa","rolwaling",86.476,27.861), ("Thulagi","manang",84.485,28.488)]:
    anc=H.load_anc(b); p=H.trace(anc,lon,lat); pop,first,drop=H.exposure(anc,p)
    tr=anc["tr"]; pts=[(round(tr[2]+(c+.5)*tr[0],3), round(tr[5]+(r+.5)*tr[4],3), int(d/1000)) for r,c,d in p[::60]]
    print(name, "len km", round(p[-1][2]/1000,1), "pop", int(pop), "first settle km", first, "drop", drop, "steep", round(H.ring_steepness(anc,lon,lat),2))
    print("   ", pts)
