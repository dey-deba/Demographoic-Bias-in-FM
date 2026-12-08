"""Extract frozen patch embeddings for every WSI, one encoder at a time.

Replaces L0/embUNI.py, embHOP.py, embV.py, embV1.py, embMMM.py, embRESNET.py
(and the older wsi_emb/*). Behaviour is unchanged: one .pt file per slide with
the [N, D] patch embeddings plus the slide's metadata, and a
wsi_embedding_manifest.csv per cohort. Finished slides are skipped, so a crashed
run can just be restarted.

Usage (from the repo root):
    python -m embeddings.extract_embeddings --model uni \
        --manifest LGG=/data/L0_Manifest/ManifestLGG.csv \
        --manifest LUAD=/data/L0_Manifest/ManifestLUAD.csv \
        --manifest LUSC=/data/L0_Manifest/ManifestLUSC.csv \
        --out-dir /data/L0WSIEmb/embeddings_UNI

Output:
    <out-dir>/<COHORT>/embeddings/<slide_id>/wsi_embeddings.pt
    <out-dir>/<COHORT>/wsi_embedding_manifest.csv

Gated Hugging Face models (UNI, Virchow, H-Optimus) need HF_TOKEN in the environment.
"""
import argparse
import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from embeddings.models import MODEL_KEYS, build

PATCH_COL, GROUP_COL = "patch_path", "group_id"
CONSTANT_PER_SLIDE = ["slide_id", "case_code", "group_id", "gender", "race", "ethnicity", "age_at_index"]


class PatchDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        try:
            return self.transform(Image.open(p).convert("RGB")), p
        except Exception:
            return None   # unreadable patch is skipped, as in the original


def collate_skip_none(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None, None
    imgs, paths = zip(*batch)
    return torch.stack(imgs), list(paths)


def row_from_saved(pt_path: Path, cohort: str, gid: str) -> dict:
    obj = torch.load(pt_path, map_location="cpu", weights_only=False)
    row = dict(obj.get("metadata") or {})
    row.update(dataset=obj.get("dataset", cohort), n_patches=int(obj["embeddings"].shape[0]),
               embedding_dim=int(obj["embeddings"].shape[1]), embedding_path=str(pt_path))
    row.setdefault("group_id", obj.get("group_id", gid))
    return row


def encode_cohort(cohort, manifest_csv, out_dir: Path, fwd, transform, model_name, device, batch_size, workers):
    df = pd.read_csv(manifest_csv)
    for c in (PATCH_COL, GROUP_COL):
        if c not in df.columns:
            raise ValueError(f"{manifest_csv} missing column {c}")
    df[PATCH_COL] = df[PATCH_COL].astype(str)
    df[GROUP_COL] = df[GROUP_COL].astype(str)

    emb_root = out_dir / cohort / "embeddings"
    emb_root.mkdir(parents=True, exist_ok=True)
    groups = df.groupby(GROUP_COL, sort=False)
    print(f"\n=== {cohort}: {len(df)} patches, {len(groups)} slides, "
          f"{df['case_code'].nunique() if 'case_code' in df else '?'} cases")

    rows = []
    for gid, wsi_df in tqdm(groups, total=len(groups), desc=cohort):
        gid = str(gid)
        for c in CONSTANT_PER_SLIDE:
            if c in wsi_df and wsi_df[c].nunique(dropna=False) != 1:
                raise ValueError(f"{cohort} {gid}: column '{c}' varies within one slide")

        out_path = emb_root / gid / "wsi_embeddings.pt"
        if out_path.exists():
            try:
                rows.append(row_from_saved(out_path, cohort, gid))
                continue
            except Exception as e:
                print(f"WARNING: {out_path} unreadable ({e}); recomputing")

        loader = DataLoader(PatchDataset(wsi_df[PATCH_COL].tolist(), transform), batch_size=batch_size,
                            shuffle=False, num_workers=workers, pin_memory=(device.type == "cuda"),
                            collate_fn=collate_skip_none, persistent_workers=(workers > 0))
        embs, kept = [], []
        with torch.inference_mode():
            for x, paths in loader:
                if x is None:
                    continue
                x = x.to(device, non_blocking=True)
                if device.type == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        e = fwd(x)
                else:
                    e = fwd(x)
                embs.append(e.float().cpu())
                kept.extend(paths)
        if not embs:
            print(f"WARNING: {cohort} {gid}: no readable patches, skipped")
            continue

        E = torch.cat(embs)
        meta = wsi_df.iloc[0].to_dict()
        meta.pop(PATCH_COL, None)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"embeddings": E, "patch_paths": kept, "group_id": gid, "dataset": cohort,
                    "model": model_name, "metadata": meta}, out_path)
        rows.append({**meta, "dataset": cohort, "n_patches": int(E.shape[0]),
                     "embedding_dim": int(E.shape[1]), "embedding_path": str(out_path)})

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df["group_id"] = out_df["group_id"].astype(str)
        out_df = out_df.drop_duplicates("group_id").reset_index(drop=True)
    path = out_dir / cohort / "wsi_embedding_manifest.csv"
    out_df.to_csv(path, index=False)
    print(f"[{cohort}] {len(out_df)} slides -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=MODEL_KEYS)
    ap.add_argument("--manifest", action="append", required=True, metavar="COHORT=PATH",
                    help="patch manifest per cohort (from preprocessing/03_build_patch_manifest.py)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if os.environ.get("HF_TOKEN"):
        from huggingface_hub import login
        login(token=os.environ["HF_TOKEN"])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    fwd, tf, name, default_bs = build(args.model, device)
    print(f"Model {name} on {device}")

    for item in args.manifest:
        cohort, path = item.split("=", 1)
        encode_cohort(cohort, path, Path(args.out_dir), fwd, tf, name, device,
                      args.batch_size or default_bs, args.workers)


if __name__ == "__main__":
    main()
