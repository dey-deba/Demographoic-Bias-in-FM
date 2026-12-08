"""Step 2: tile each .svs into 448x448 tissue patches (thesis Section 3.2).

From helpers/getPatches.py: non-overlapping tiles, HSV saturation > 20, morphological
open + close (5x5), keep tiles with >= 50% tissue. Saved as
<out>/<slide_name>/<slide_name>_y{Y}_x{X}_r{ratio}.png

IMPORTANT, level 1:
  The original script passed the loop coordinates straight to read_region(), which
  expects level-0 coordinates, while looping only over the level-1 image size.
  For LEVEL=1 that means tiles overlap heavily and only the top-left part of each
  slide is covered. This version fixes it (loops in level-0 coordinates with a
  stride of 448 * downsample). To reproduce the thesis' L1 patches exactly, add
  --legacy-coords. Check whether your L1 patches were affected with:
      python preprocessing/02_extract_patches.py --check-legacy <slide.svs> <patch_folder>

    python preprocessing/02_extract_patches.py --slides /data/tcga_lgg --out /data/patches/L0/LGG --level 0
"""
import argparse
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

PATCH_SIZE = 448
SAT_THRESH = 20
TISSUE_RATIO_THRESHOLD = 0.5
KERNEL_SIZE = 5


def tissue_ratio(patch_rgb: np.ndarray) -> float:
    sat = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    mask = (sat > SAT_THRESH).astype(np.uint8) * 255
    k = np.ones((KERNEL_SIZE, KERNEL_SIZE), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return float(np.mean(mask == 255))


def patchify(svs_path: str, out_root: str, level: int, legacy: bool):
    import openslide
    name = Path(svs_path).stem
    out_dir = Path(out_root) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    slide = openslide.OpenSlide(svs_path)
    W, H = slide.level_dimensions[level]
    if legacy:
        # original behaviour: level-N size, level-0 step of PATCH_SIZE
        coords = [(x, y) for y in range(0, H - PATCH_SIZE + 1, PATCH_SIZE)
                  for x in range(0, W - PATCH_SIZE + 1, PATCH_SIZE)]
    else:
        ds = slide.level_downsamples[level]
        W0, H0 = slide.level_dimensions[0]
        step0 = int(round(PATCH_SIZE * ds))
        coords = [(x, y) for y in range(0, H0 - step0 + 1, step0)
                  for x in range(0, W0 - step0 + 1, step0)]

    saved = 0
    for x, y in coords:   # x, y are level-0 coordinates, as read_region expects
        rgb = np.array(slide.read_region((x, y), level, (PATCH_SIZE, PATCH_SIZE)))[:, :, :3]
        r = tissue_ratio(rgb)
        if r < TISSUE_RATIO_THRESHOLD:
            continue
        cv2.imwrite(str(out_dir / f"{name}_y{y}_x{x}_r{r:.2f}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        saved += 1
    slide.close()
    if saved == 0:
        out_dir.rmdir()
    return name, saved


def check_legacy(svs_path: str, patch_dir: str):
    """Print slide size vs the largest patch coordinate in an existing patch folder."""
    import openslide
    s = openslide.OpenSlide(svs_path)
    xs, ys = [], []
    for p in Path(patch_dir).glob("*.png"):
        m = re.search(r"_y(\d+)_x(\d+)_", p.name)
        if m:
            ys.append(int(m.group(1)))
            xs.append(int(m.group(2)))
    print("level dims     :", s.level_dimensions)
    print("downsamples    :", s.level_downsamples)
    print("max patch x, y :", max(xs), max(ys), f"({len(xs)} patches)")
    print("If max x/y stay below the level-1 size while the slide's level-0 size is much larger,"
          " the patches were made with the legacy (top-left only, overlapping) loop.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slides", help="folder searched recursively for *.svs")
    ap.add_argument("--out")
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--legacy-coords", action="store_true", help="reproduce the original (buggy for level>0) tiling")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--check-legacy", nargs=2, metavar=("SVS", "PATCH_DIR"))
    args = ap.parse_args()

    if args.check_legacy:
        check_legacy(*args.check_legacy)
        return

    Path(args.out).mkdir(parents=True, exist_ok=True)
    svs = [str(p) for p in Path(args.slides).rglob("*.svs")]
    print(f"{len(svs)} slides, level {args.level}, legacy={args.legacy_coords}")
    total = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(patchify, p, args.out, args.level, args.legacy_coords) for p in svs]
        for f in as_completed(futs):
            name, n = f.result()
            total += n
            print(f"{name}: {n} patches")
    print(f"Total patches: {total} -> {args.out}")


if __name__ == "__main__":
    main()
