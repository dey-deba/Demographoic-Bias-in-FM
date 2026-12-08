"""Encoder registry: how each frozen model is loaded and how a patch batch becomes a vector.

Settings copied from the original L0/emb*.py scripts.

key        | original script | output dim | notes
-----------|-----------------|------------|------------------------------------------------
uni        | embUNI.py       | 1024       | timm hf-hub:MahmoodLab/uni, Resize 224, ImageNet norm
hoptimus0  | embHOP.py       | 1536       | timm hf-hub:bioptimus/H-optimus-0, Resize 224, H-Optimus norm
virchow2   | embV.py         | 2560       | class token + mean of patch tokens (skips 4 register tokens)
virchow    | embV1.py        | 2560       | Virchow v1, class token + mean patch tokens. Needed for PRISM
mmm        | embMMM.py       | 512        | MMM UNICORN encoder + squeezer, no resize, no normalisation
resnet18   | embRESNET.py    | 512        | torchvision ImageNet-1K weights, fc removed, Resize 224
"""
import torch
from torchvision import transforms

IMAGENET = dict(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))


def _timm_vit(name, **kw):
    import timm
    return timm.create_model(name, pretrained=True, **kw)


def build(key: str, device: torch.device):
    """Returns (forward_fn, transform, model_name, default_batch_size)."""
    key = key.lower()

    if key == "uni":
        m = _timm_vit("hf-hub:MahmoodLab/uni", init_values=1e-5, dynamic_img_size=False, num_classes=0)
        m = m.to(device).eval()
        tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(**IMAGENET)])
        return m, tf, "hf-hub:MahmoodLab/uni", 128

    if key == "hoptimus0":
        m = _timm_vit("hf-hub:bioptimus/H-optimus-0", init_values=1e-5, dynamic_img_size=False, num_classes=0)
        m = m.to(device).eval()
        tf = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize(mean=(0.707223, 0.578729, 0.703617), std=(0.211883, 0.230117, 0.177517)),
        ])
        return m, tf, "hf-hub:bioptimus/H-optimus-0", 128

    if key in ("virchow", "virchow2"):
        from timm.data import resolve_data_config
        from timm.data.transforms_factory import create_transform
        from timm.layers import SwiGLUPacked
        name = "hf-hub:paige-ai/Virchow2" if key == "virchow2" else "hf-hub:paige-ai/Virchow"
        first_patch_token = 5 if key == "virchow2" else 1   # Virchow2 has 4 register tokens
        m = _timm_vit(name, mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU).to(device).eval()
        tf = create_transform(**resolve_data_config(m.pretrained_cfg, model=m))

        def fwd(x):
            out = m(x)
            return torch.cat([out[:, 0], out[:, first_patch_token:].mean(1)], dim=-1)
        return fwd, tf, name, 128

    if key == "mmm":
        # needs: pip install MedicalMultitaskModeling ; env MMM_LICENSE_ACCEPTED="i accept"
        from mmm.api.M3Model import M3Model, M3_MODELS, UNICORN_ENCODER
        m3 = M3Model(M3_MODELS[UNICORN_ENCODER])
        enc, sq = m3["encoder"].to(device).eval(), m3["squeezer"].to(device).eval()
        for p in list(enc.parameters()) + list(sq.parameters()):
            p.requires_grad = False

        def fwd(x):
            return sq(enc(x))[0].mean(dim=(2, 3))   # [B,512,H,W] -> [B,512]
        return fwd, transforms.ToTensor(), "MMM_encoder+squeezer", 128

    if key == "resnet18":
        import torch.nn as nn
        import torchvision.models as models
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Identity()
        m = m.to(device).eval()
        tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(**IMAGENET)])
        return m, tf, "torchvision/resnet18_imagenet1k_v1", 256

    raise ValueError(f"Unknown model '{key}'. Choose from: uni hoptimus0 virchow2 virchow mmm resnet18")


MODEL_KEYS = ["uni", "hoptimus0", "virchow2", "virchow", "mmm", "resnet18"]
