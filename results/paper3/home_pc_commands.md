# Check the home PC for the original RGB and NIR files

Run the steps in order on the home PC unless a step says "cluster". Nothing here deletes or downloads imagery. About
104 GB of RGB and 24 GB of infrared are needed. The cluster project has about 179 GB free.

**1. Get the file list and the checker.**

```bash
cd ~/bw_treenet && git pull
```

**2. List every candidate file with its size in bytes, name and folder.**

```bash
find -L ~/bw_treenet/data/raw -type f -iname "*.tif" \( -ipath "*rgb*" -o -ipath "*IRF*" \) -printf "%s\t%f\t%h\n" | sort -t$'\t' -k3,3 -k2,2 > ~/paper3_inventory.tsv
```

**3. Show the number of files and GB per folder.**

```bash
awk -F'\t' '{n[$3]++; s[$3]+=$1} END {for (d in n) printf "%5d files %8.1f GB  %s\n", n[d], s[d]/1e9, d}' ~/paper3_inventory.tsv
```

**4. Show the flight years.** In Lantmäteriet names the last two digits are the year: `_mr24` = 2024, `_fm16` = RGB 2016,
`_im16` = infrared 2016.

```bash
cut -f2 ~/paper3_inventory.tsv | sed -nE 's/.*_[a-z]{2}([0-9]{2})\.tif$/20\1/Ip; t; s/.*((19|20)[0-9]{2}).*/\1/p' | sort | uniq -c
```

**5. Look at names, sizes and folders.** Press `q` to leave.

```bash
less -S ~/paper3_inventory.tsv
```

**6. Compare with the 335 files Paper 3 needs.** It finds files by name, then by exact size if they were renamed.

```bash
python3 ~/bw_treenet/scripts/62_paper3_check_sources.py --root ~/bw_treenet/data/raw --out ~
```

Send me this table. If files may be on another disk, repeat step 6 with that disk after `--root`. Every run overwrites
`~/paper3_have.txt` and `~/paper3_missing.txt`.

**7. Check bands, data type and CRS of the first file found.**

```bash
gdalinfo "$(head -n 1 ~/paper3_have.txt)" | grep -E "Size is|Pixel Size|ID\[|^Band"
```

**8. Check whether the original canopy raster marks its unmapped area** (for `label_mask_proposal.md`).

```bash
for c in gtb sth; do gdalinfo ~/bw_treenet/data/raw/$c/canopy/tradtackning_binar3m.tif | grep -E "Size is|^Band|NoData|Mask"; done
```

**9. Log in to the cluster** (password and code), so the copy can use the open connection.

```bash
ssh arr
```

**10. Cluster: make the target folder.** Leave this window open.

```bash
mkdir -p /nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet/data/raw/paper3_rgb
```

**11. Home PC, second window: copy the files found.** Only complete files are in the list. If the copy stops, running it
again starts from the first file.

```bash
xargs -a ~/paper3_have.txt -d '\n' sh -c 'scp -p "$@" arr:/nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet/data/raw/paper3_rgb/' _
```

**12. Cluster: check that everything arrived complete.**

```bash
cd /nobackup/proj/disk/naiss2026-4-1108/personal/bklobucar/bw_treenet && python3 scripts/62_paper3_check_sources.py --root data/raw/paper3_rgb --out results/paper3
```

Notes:

- The 13 edge files have no known size yet, so step 6 checks only their names.
- `gtb/rgbi_latest` on the home PC holds Stockholm 2023 by mistake (Paper 2 notes). Step 6 ignores those files.
- One Malmö tile may come from a 2022 flight (Paper 2 notes). If you see a Malmö file ending in `22.tif`, tell me.
