"""Make a small test batch (like the grader's data/batch_01.csv) from our own train.txt.
Usage: python scripts/make_test_batch.py data/batch_00.csv [rows]"""
import csv, random, sys
out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1000
ids = [l.strip() for l in open("train.txt") if l.strip()]
rows = random.Random(143).sample(ids, n)
with open(out, "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["image_id", "label"])
    for r in rows:
        w.writerow([r, r.split("/")[0]])
print(f"wrote {out} with {n} rows")
