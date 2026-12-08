"""Experiment 3, step 1: turn Virchow v1 tile embeddings into PRISM slide embeddings.

From L0/PRISM.py. PRISM (paige-ai/Prism) is built on Virchow **v1** tile embeddings
(2560-d = class token + mean patch tokens), so the input must come from
`embeddings.extract_embeddings --model virchow`, not virchow2.
Needs HF_TOKEN with access to paige-ai/Prism.

    python experiments/exp3_aggregation_prism/prism_encode.py \
        --manifest LGG=/data/L1/embeddings_VIRCHOW_v1/LGG/wsi_embedding_manifest.csv \
        --manifest LUAD=... --manifest LUSC=... --out-dir /data/L1/PRISM

Output per slide: {"slide_embedding": [D], "image_latents": [T, D'], "metadata": ...}
"""
import argparse
import os
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

PRISM_MODEL, PRISM_REVISION = "paige-ai/Prism", "main"


def encode(cohort, manifest, out_dir: Path, prism, device):
    df = pd.read_csv(manifest)
    df["group_id"] = df["group_id"].astype(str)
    emb_root = out_dir / cohort / "embeddings"
    rows = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{cohort} PRISM"):
        gid, src = row["group_id"], Path(row["embedding_path"])
        out = emb_root / gid / "prism_slide_embedding.pt"
        if out.exists():
            o = torch.load(out, map_location="cpu", weights_only=False)
            rows.append({**o["metadata"], "dataset": cohort, "group_id": gid,
                         "embedding_dim": int(o["slide_embedding"].shape[-1]), "embedding_path": str(out)})
            continue
        try:
            s = torch.load(src, map_location="cpu", weights_only=False)
            tiles = s["embeddings"]
            if tiles.ndim != 2 or tiles.shape[1] != 2560:
                raise ValueError(f"expected Virchow v1 [N, 2560], got {tuple(tiles.shape)}")
            meta = dict(s.get("metadata") or {})
            meta.update({k: v for k, v in row.items() if not pd.isna(v)})

            with torch.inference_mode():
                x = tiles.unsqueeze(0).to(device)
                if device.type == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        reps = prism.slide_representations(x)
                else:
                    reps = prism.slide_representations(x)
            emb = reps["image_embedding"].squeeze(0).float().cpu()
            lat = reps["image_latents"].squeeze(0).float().cpu()

            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"slide_embedding": emb, "image_latents": lat, "group_id": gid, "dataset": cohort,
                        "model": PRISM_MODEL, "model_revision": PRISM_REVISION,
                        "source_embedding_path": str(src), "metadata": meta}, out)
            rows.append({**meta, "dataset": cohort, "group_id": gid, "embedding_dim": int(emb.shape[0]),
                         "embedding_path": str(out), "source_embedding_path": str(src)})
        except Exception as e:
            print(f"WARNING: {cohort} {gid} failed: {e}")

    out_df = pd.DataFrame(rows).drop_duplicates("group_id")
    path = out_dir / cohort / "wsi_embedding_manifest.csv"
    out_df.to_csv(path, index=False)
    print(f"[{cohort}] {len(out_df)} slides -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", action="append", required=True, metavar="COHORT=PATH")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Set HF_TOKEN (needs access to paige-ai/Prism)")
    from huggingface_hub import login
    from transformers import AutoModel
    login(token=token)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    prism = AutoModel.from_pretrained(PRISM_MODEL, trust_remote_code=True, token=token,
                                      revision=PRISM_REVISION).to(device).eval()
    for item in args.manifest:
        cohort, path = item.split("=", 1)
        encode(cohort, path, Path(args.out_dir), prism, device)


if __name__ == "__main__":
    main()
