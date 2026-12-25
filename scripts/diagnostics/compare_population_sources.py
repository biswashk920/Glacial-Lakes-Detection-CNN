import ee
ee.Initialize(project=__import__("os").environ["EE_PROJECT"])
pts={"Namche":(86.714,27.805),"Phakding":(86.712,27.740),"Dingboche":(86.831,27.892),"Thame":(86.652,27.833),"Manang":(84.017,28.667)}
ghsl=ee.ImageCollection("JRC/GHSL/P2023A/GHS_POP").filter(ee.Filter.eq("system:index","2020")).first()
print("ghsl bands", ghsl.bandNames().getInfo())
ob=ee.FeatureCollection("GOOGLE/Research/open-buildings/v3/polygons")
for n,(lo,la) in pts.items():
    g=ee.Geometry.Point([lo,la]).buffer(1000).bounds()
    p=ghsl.reduceRegion(ee.Reducer.sum(),g,100).getInfo()
    nb=ob.filterBounds(g).size().getInfo()
    print(n,"GHSL pop 2km box:",{k:round(v) for k,v in p.items()},"open buildings:",nb, flush=True)
