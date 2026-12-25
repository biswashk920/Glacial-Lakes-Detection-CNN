import rasterio, glob, numpy as np
for b in ["kanchenjunga","arun_barun","khumbu","rolwaling","langtang","manang","humla"]:
    row=[]
    for e in ["past","recent"]:
        tot=gap=0
        for f in glob.glob(rf"D:/GlacierFind/data/imagery/{e}/{b}/*.tif"):
            with rasterio.open(f) as s: a=s.read(1, out_shape=(250,250))
            tot+=a.size; gap+=(a==0).sum()
        row.append(f"{e} gap {100*gap/tot:.2f}%")
    print(b, row)
