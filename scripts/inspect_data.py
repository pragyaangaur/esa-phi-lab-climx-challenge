import sys, glob, xarray as xr, pandas as pd
root = sys.argv[1]
for f in sorted(glob.glob(root + "/archive/*.nc")):
    ds = xr.open_dataset(f)
    print("=====", f.split("/")[-1])
    print(ds)
    print()
s = pd.read_parquet(root + "/sample_submission.parquet")
print(s.shape); print(s.head()); print(s.describe().T)
