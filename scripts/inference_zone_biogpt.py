
import torch
import torch.nn as nn
import os, json, argparse
from PIL import Image
from pycocotools.coco import COCO
from tqdm import tqdm
from torchvision import transforms
from transformers import BioGptTokenizer, BioGptForCausalLM
from scipy.ndimage import gaussian_filter
import numpy as np

torch.hub.set_dir("/home/teaching/.cache/torch/hub")

class ZoneAwareDeCapBioGPT(nn.Module):
    def __init__(self, prefix_size=768):
        super().__init__()
        self.biogpt        = BioGptForCausalLM.from_pretrained(
                                 "microsoft/biogpt", cache_dir="/tmp/hf_cache")
        gpt_dim            = self.biogpt.config.hidden_size
        self.core_proj     = nn.Linear(prefix_size, gpt_dim, bias=True)
        self.boundary_proj = nn.Linear(prefix_size, gpt_dim, bias=True)
        self.margin_proj   = nn.Linear(prefix_size, gpt_dim, bias=True)
        self.zone_weights  = nn.Parameter(torch.ones(3) / 3)

    def fuse_zones(self, core, boundary, margin):
        weights    = torch.softmax(self.zone_weights, dim=0)
        fused      = weights[0]*self.core_proj(core) +                      weights[1]*self.boundary_proj(boundary) +                      weights[2]*self.margin_proj(margin)
        return fused.unsqueeze(1)

    def generate_caption(self, core, boundary, margin, max_len=80, device="cuda"):
        tokenizer  = BioGptTokenizer.from_pretrained(
                         "microsoft/biogpt", cache_dir="/tmp/hf_cache")
        period_id  = tokenizer.encode(".", add_special_tokens=False)[0]
        eos_id     = tokenizer.eos_token_id

        with torch.no_grad():
            prefix_emb = self.fuse_zones(core, boundary, margin)
            bos_tensor = torch.zeros(1, 1, dtype=torch.long, device=device)
            bos_emb    = self.biogpt.biogpt.embed_tokens(bos_tensor)
            emb        = torch.cat([prefix_emb, bos_emb], dim=1)
            tokens     = []
            period_count = 0

            for _ in range(max_len):
                out    = self.biogpt(inputs_embeds=emb)
                logits = out.logits[:, -1, :].clone()
                if len(tokens) < 10:
                    logits[0, eos_id] = -1e9
                next_token = torch.argmax(logits, dim=-1)
                tok_id     = next_token.item()
                if tok_id == eos_id and len(tokens) > 5:
                    break
                tokens.append(tok_id)
                if tok_id == period_id:
                    period_count += 1
                    if period_count >= 2:
                        break
                tok_emb = self.biogpt.biogpt.embed_tokens(next_token.unsqueeze(0))
                emb     = torch.cat([emb, tok_emb], dim=1)

        caption = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        caption = caption.lstrip("( ").strip()
        if caption and not caption.endswith("."):
            caption += "."
        return caption

def extract_zone_features(dino, tensor, sigma=2.0, core_pct=75, boundary_pct=40):
    with torch.no_grad():
        out          = dino.forward_features(tensor)
        patch_tokens = out["x_norm_patchtokens"]
        cls_token    = out["x_norm_clstoken"]
    cls_norm    = cls_token / cls_token.norm(dim=-1, keepdim=True)
    patch_norm  = patch_tokens / patch_tokens.norm(dim=-1, keepdim=True)
    attn_scores = (cls_norm.unsqueeze(1) * patch_norm).sum(dim=-1)[0]
    h = w       = 37
    attn_map    = attn_scores.cpu().numpy().reshape(h, w)
    attn_smooth = gaussian_filter(attn_map, sigma=sigma)
    attn_norm   = (attn_smooth - attn_smooth.min()) / (attn_smooth.max() - attn_smooth.min() + 1e-8)
    attn_flat   = attn_norm.flatten()
    core_mask     = torch.tensor(attn_flat >= np.percentile(attn_flat, core_pct)).bool()
    boundary_mask = torch.tensor((attn_flat >= np.percentile(attn_flat, boundary_pct)) &
                                  (attn_flat < np.percentile(attn_flat, core_pct))).bool()
    margin_mask   = torch.tensor(attn_flat < np.percentile(attn_flat, boundary_pct)).bool()
    patches       = patch_tokens[0]
    return patches[core_mask].mean(dim=0), patches[boundary_mask].mean(dim=0), patches[margin_mask].mean(dim=0)

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = ZoneAwareDeCapBioGPT(prefix_size=768).to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()
    print(f"Loaded from {args.weights}")

    weights = torch.softmax(model.zone_weights, dim=0)
    print(f"Zone weights — Core: {weights[0]:.4f}  Boundary: {weights[1]:.4f}  Margin: {weights[2]:.4f}")

    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg")
    dino.to(device).eval()

    transform = transforms.Compose([
        transforms.Resize(518, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(518),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    gt_coco     = COCO(args.ann_file)
    predictions = {"images": [], "annotations": [],
                   "categories": [{"id":1,"name":"caption"}]}
    ann_id = 1

    for img_info in tqdm(gt_coco.imgs.values(), desc="Generating captions"):
        img_path = os.path.join(args.image_dir, img_info["file_name"])
        try:
            img    = Image.open(img_path).convert("RGB")
            tensor = transform(img).unsqueeze(0).to(device)
            core, boundary, margin = extract_zone_features(dino, tensor)
            core     = core.unsqueeze(0).to(device)
            boundary = boundary.unsqueeze(0).to(device)
            margin   = margin.unsqueeze(0).to(device)
            caption  = model.generate_caption(core, boundary, margin, device=device)
            predictions["images"].append({"id": img_info["id"], "file_name": img_info["file_name"]})
            predictions["annotations"].append({
                "id": ann_id, "image_id": img_info["id"],
                "category_id": 1, "caption": caption
            })
            ann_id += 1
        except Exception as e:
            print(f"  ERROR {img_info['file_name']}: {e}")

    with open(args.output, "w") as f:
        json.dump(predictions, f, indent=2)

    print(f"Done! {len(predictions['annotations'])} captions saved to {args.output}")
    print("Sample captions:")
    for ann in predictions["annotations"][:5]:
        print(f"  {ann['caption']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights",   required=True)
    parser.add_argument("--ann_file",  required=True)
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--output",    required=True)
    args = parser.parse_args()
    main(args)
