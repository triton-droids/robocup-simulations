#!/usr/bin/env python3
"""Compose field|ego_rgb|ego_depth|lidar side-by-side mp4 from a run dir.

Usage: compose_sidebyside.py <run_dir> <out.mp4>
Run dir must contain isaac3v3.mp4, ego_rgb.mp4, ego_depth.mp4, lidar_clouds.npz.
Output 1920x1080 @12fps: field left (1280x720 padded), right column 640 wide
with ego RGB / ego depth / top-down LiDAR panels (640x360 each).
LiDAR scans are world coords; orange = elevated returns (z>0.25), gray = ground.
"""
import subprocess, sys, os
import numpy as np
from PIL import Image, ImageDraw

run, out = sys.argv[1], sys.argv[2]
W, H, FPS = 640, 360, 12
d = np.load(os.path.join(run, "lidar_clouds.npz"))
scans = [d[f"scan_{i}"] for i in range(len(d.files))]
n_frames = int(len(scans) * 6.25)  # 360 scans/180s -> 2250 @12fps; scales with duration

def lidar_frame(scan):
    img = Image.new("RGB", (W, H), (18, 24, 18))
    dr = ImageDraw.Draw(img)
    # field rect x[-4.5,4.5] y[-3,3] -> panel with margin
    def px(x, y):
        return (W / 2 + x * 62, H / 2 - y * 52)
    x0, y0 = px(-4.5, 3.0); x1, y1 = px(4.5, -3.0)
    dr.rectangle([x0, y0, x1, y1], outline=(90, 160, 90), width=2)
    dr.line([W / 2, y0, W / 2, y1], fill=(90, 160, 90), width=1)
    if len(scan):
        ground = scan[scan[:, 2] <= 0.25]
        elev = scan[scan[:, 2] > 0.25]
        for pts, col in ((ground, (110, 110, 110)), (elev, (255, 140, 0))):
            for x, y, _z in pts[::2]:
                u, v = px(float(x), float(y))
                if 0 <= u < W and 0 <= v < H:
                    img.putpixel((int(u), int(v)), col)
    dr.text((8, 6), "LiDAR top-down (orange=elevated)", fill=(220, 220, 220))
    return img

lidar_mp4 = os.path.join(run, "_lidar_panel.mp4")
p = subprocess.Popen(
    ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
     "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
     "-pix_fmt", "yuv420p", "-crf", "20", lidar_mp4],
    stdin=subprocess.PIPE)
cache = {}
for f in range(n_frames):
    si = min(len(scans) - 1, f * len(scans) // n_frames)
    if si not in cache:
        cache = {si: lidar_frame(scans[si]).tobytes()}
    p.stdin.write(cache[si])
p.stdin.close(); p.wait()

fc = (
    "[0:v]scale=1280:720,pad=1280:1080:0:180:black[field];"
    "[1:v]scale=640:360,drawtext=text='ego RGB':x=8:y=6:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.5[rgb];"
    "[2:v]scale=640:360,drawtext=text='ego depth':x=8:y=6:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.5[dep];"
    "[rgb][dep][3:v]vstack=inputs=3[right];"
    "[field][right]hstack=inputs=2[out]"
)
cmd = ["ffmpeg", "-y", "-loglevel", "error",
       "-i", os.path.join(run, "isaac3v3.mp4"),
       "-i", os.path.join(run, "ego_rgb.mp4"),
       "-i", os.path.join(run, "ego_depth.mp4"),
       "-i", lidar_mp4,
       "-filter_complex", fc, "-map", "[out]",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-r", str(FPS), out]
subprocess.run(cmd, check=True)
print(out, os.path.getsize(out))
