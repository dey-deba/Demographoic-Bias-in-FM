"""Step 2b (Experiment 2 only): Macenko stain normalisation of every patch (thesis Section 2.6).

From helpers/stainNormalization.py. torchstain MacenkoNormalizer (numpy backend)
fitted on one target image; folder structure is mirrored. Patches where Macenko
fails are skipped and listed in failed_files.txt, so the normalised set can be a
little smaller than the original one.

    python preprocessing/02b_stain_normalize.py --in /data/patches/L1/LGG \
        --out /data/patches_stainnorm/L1/LGG --target target.png
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import cpu_count, get_context
from pathlib import Path

import cv2
from tqdm import tqdm

NORMALIZER = None


def init_worker(target_path):
    global NORMALIZER
    import torchstain
    t = cv2.cvtColor(cv2.imread(target_path), cv2.COLOR_BGR2RGB)
    NORMALIZER = torchstain.normalizers.MacenkoNormalizer(backend="numpy")
    NORMALIZER.fit(t)


def process(args):
    src, in_root, out_root = map(Path, args)
    dst = out_root / src.relative_to(in_root)
    if dst.exists():
        return "skipped", str(src), ""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        img = cv2.cvtColor(cv2.imread(str(src)), cv2.COLOR_BGR2RGB)
        norm, _, _ = NORMALIZER.normalize(I=img, stains=False)
        tmp = dst.with_name(f"{dst.stem}.tmp{dst.suffix}")
        if not cv2.imwrite(str(tmp), cv2.cvtColor(norm.clip(0, 255).astype("uint8"), cv2.COLOR_RGB2BGR)):
            raise ValueError("imwrite failed")
        os.replace(tmp, dst)
        return "done", str(src), ""
    except Exception as e:
        return "failed", str(src), str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", required=True, help="reference H&E image (original: Demographic_bias_model/target.png)")
    ap.add_argument("--workers", type=int, default=min(16, cpu_count()))
    args = ap.parse_args()

    tasks = [(str(p), args.inp, args.out) for p in Path(args.inp).rglob("*.png")]
    print(f"{len(tasks)} patches")
    failed = []
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(args.target,),
                             mp_context=get_context("spawn")) as ex:
        for status, path, err in tqdm(ex.map(process, tasks, chunksize=64), total=len(tasks)):
            if status == "failed":
                failed.append(f"{path}\t{err}")
    if failed:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "failed_files.txt").write_text("\n".join(failed))
        print(f"{len(failed)} patches failed, see failed_files.txt")


if __name__ == "__main__":
    main()
