
import torch
import pickle
import json
import os
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from scipy.ndimage import gaussian_filter
import argparse

torch.hub.set_dir("/home/teaching/.cache/torch/hub")

def extract_zone_features(dino, tensor, sigma=2.0,
                           core_pct=75, boundary_pct=40):
    """
    Extract core, boundary and margin features from image
    using DINOv2 attention-based zone detection.
    """
    with torch.no_grad():
        out          = dino.forward_features(tensor)
        patch_tokens = out["x_norm_patchtokens"]  # [1, 1369, 768]
        cls_token    = out["x_norm_clstoken"]     # [1, 768]

    # Compute attention scores
    cls_norm    = cls_token / cls_token.norm(dim=-1, keepdim=True)
    patch_norm  = patch_tokens / patch_tokens.norm(dim=-1, keepdim=True)
    attn_scores = (cls_norm.unsqueeze(1) * patch_norm).sum(dim=-1)[0]  # [1369]

    # Smooth attention map
    h = w       = 37
    attn_map    = attn_scores.cpu().numpy().reshape(h, w)
    attn_smooth = gaussian_filter(attn_map, sigma=sigma)
    attn_norm   = (attn_smooth - attn_smooth.min()) / (attn_smooth.max() - attn_smooth.min() + 1e-8)

    # Zone thresholds
    core_thresh     = np.percentile(attn_norm, core_pct)
    boundary_thresh = np.percentile(attn_norm, boundary_pct)

    attn_flat = attn_norm.flatten()  # [1369]

    core_mask     = torch.tensor(attn_flat >= core_thresh).bool()
    boundary_mask = torch.tensor((attn_flat >= boundary_thresh) &
                                  (attn_flat < core_thresh)).bool()
    margin_mask   = torch.tensor(attn_flat < boundary_thresh).bool()

    patches = patch_tokens[0]  # [1369, 768]

    # Average features per zone
    core_feat     = patches[core_mask].mean(dim=0)     # [768]
    boundary_feat = patches[boundary_mask].mean(dim=0) # [768]
    margin_feat   = patches[margin_mask].mean(dim=0)   # [768]

    return core_feat, boundary_feat, margin_feat

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load DINOv2
    print("Loading DINOv2...")
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg")
    dino.to(device).eval()

    transform = transforms.Compose([
        transforms.Resize(518, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(518),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    # Load annotations
    with open(args.captions_file) as f:
        data = json.load(f)

    img_id_to_info = {img["id"]: img for img in data["images"]}
    annotations    = data["annotations"]
    print(f"Total annotations: {len(annotations)}")

    # Extract zone features
    results    = []
    skipped    = 0

    for ann in tqdm(annotations, desc="Extracting zone features"):
        img_id   = ann["image_id"]
        caption  = ann["caption"]
        img_info = img_id_to_info.get(img_id)

        if img_info is None:
            skipped += 1
            continue

        img_path = os.path.join(args.image_dir, img_info["file_name"])
        if not os.path.exists(img_path):
            skipped += 1
            continue

        try:
            img    = Image.open(img_path).convert("RGB")
            tensor = transform(img).unsqueeze(0).to(device)

            core_feat, boundary_feat, margin_feat = extract_zone_features(
                dino, tensor,
                sigma=args.sigma,
                core_pct=args.core_pct,
                boundary_pct=args.boundary_pct
            )

            results.append({
                "caption"      : caption,
                "image_id"     : img_id,
                "core_feat"    : core_feat.cpu(),
                "boundary_feat": boundary_feat.cpu(),
                "margin_feat"  : margin_feat.cpu(),
            })

        except Exception as e:
            print(f"  ERROR {img_info['file_name']}: {e}")
            skipped += 1

    print(f"Extracted: {len(results)}  Skipped: {skipped}")

    # Save
    torch.save({"annotations": results}, args.output)
    print(f"Saved to {args.output}")
    print(f"Sample core feat shape    : {results[0]['core_feat'].shape}")
    print(f"Sample boundary feat shape: {results[0]['boundary_feat'].shape}")
    print(f"Sample margin feat shape  : {results[0]['margin_feat'].shape}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir",    required=True)
    parser.add_argument("--captions_file",required=True)
    parser.add_argument("--output",       required=True)
    parser.add_argument("--sigma",        type=float, default=2.0)
    parser.add_argument("--core_pct",     type=float, default=75)
    parser.add_argument("--boundary_pct", type=float, default=40)
    args = parser.parse_args()
    main(args)
