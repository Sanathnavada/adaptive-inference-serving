import sqlite3
SMS = 82
for tag in ("resnet50_b8", "mobilenet_b16", "encoder_b8"):
    db = sqlite3.connect(f"/root/out/nsys/{tag}.sqlite")
    rows = db.execute("SELECT gridX*gridY*gridZ, blockX*blockY*blockZ, end-start FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
    tot = sum(r[2] for r in rows)
    small = sum(r[2] for r in rows if r[0] < SMS)
    waves = sum(r[2] * min(1.0, r[0] / SMS) for r in rows) / tot   # fraction of the 82 SMs that get at least one block, time weighted
    print(f"{tag}: {len(rows)} kernels, kernel time {tot/1e6:.1f} ms, time in kernels with fewer blocks than SMs {100*small/tot:.0f}%, time-weighted SM coverage {100*waves:.0f}%")
    span = db.execute("SELECT max(end)-min(start) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    print(f"   GPU busy {100*tot/span:.0f}% of the captured span ({span/1e6:.1f} ms)")
    m = sqlite3.connect(f"/root/out/nsys/m_{tag}.sqlite")
    try:
        names = dict(m.execute("SELECT metricId, metricName FROM TARGET_INFO_GPU_METRICS").fetchall())
        vals = m.execute("SELECT metricId, avg(value), max(value) FROM GPU_METRICS GROUP BY metricId").fetchall()
        for i, a, mx in vals:
            if any(k in names[i] for k in ("SMs Active", "SM Issue", "Tensor Active", "DRAM Bandwidth", "Warp Occupancy", "Unallocated")):
                print(f"   {names[i]:42s} avg {a:5.1f}  max {mx:5.1f}")
    except Exception as e:
        print("   gpu metrics unavailable:", e)
