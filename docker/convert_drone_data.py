"""Convert the public drone data to the files that evaluate_real.py reads.

usage: python3 docker/convert_drone_data.py UTIAS_vicon_02022022.zip [_data]

The archive is linked from the page "UTIAS Vicon" of https://utiasdsl.github.io/utias_ra_loc
(16 flights, 121 MB). Only the standard library is needed. Written files:
  config.yaml          position of every anchor that occurs in the flights (1 to 6), in this order
  trial*/uwb.txt       timestamp, tag, anchor, distance, std
  trial*/vicon.txt     timestamp, x, y, z (the published position; no tag offset is applied)
"""

import csv
import io
import os
import re
import sys
import zipfile


def rows(archive, name):
    with archive.open(name) as f:
        yield from csv.DictReader(io.TextIOWrapper(f, "utf-8"))


def seconds(row):
    return f"{int(row['field.header.stamp']) / 1e9:.6f}"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out = sys.argv[2] if len(sys.argv) > 2 else "_data"
    used = set()
    with zipfile.ZipFile(sys.argv[1]) as z:
        for t in range(1, 17):
            os.makedirs(f"{out}/trial{t}", exist_ok=True)
            with open(f"{out}/trial{t}/uwb.txt", "w") as f:
                for r in rows(z, f"trial{t}/range_data.csv"):
                    used.add(r["field.anchors0"])
                    print(seconds(r), r["field.mobile"], r["field.anchors0"], r["field.data0"],
                          r["field.covariance0"], sep=",", file=f)
            with open(f"{out}/trial{t}/vicon.txt", "w") as f:
                for r in rows(z, f"trial{t}/ground_truth.csv"):
                    print(seconds(r), *(r[f"field.pose.position.{c}"] for c in "xyz"), sep=",", file=f)
        config = z.read("configs/robot_config.yaml").decode()
    anchors = re.findall(r"^\s+(anchor_\d+):\s*\n\s+pos:\s*(\[[^\]]+\])", config, re.M)
    with open(f"{out}/config.yaml", "w") as f:
        for name, pos in anchors:
            if name in used:
                print(f"{name}: {pos}", file=f)
    print(f"16 flights and {len(used)} anchors written to {out}")


if __name__ == "__main__":
    main()
