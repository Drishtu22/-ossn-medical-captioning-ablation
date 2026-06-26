
import torch
import torch.nn as nn
import os, sys, json, argparse
from PIL import Image
from pycocotools.coco import COCO
from tqdm import tqdm
from torchvision import transforms
from transformers import BioGptTokenizer, BioGptForCausalLM

torch.hub.set_dir("/home/teaching/.cache/torch/hub")

class DeCapBioGPT(nn.Module):
    def __init__(self, prefix_size=768):
        super().__init__()
        self.biogpt       = BioGptForCausalLM.from_pretrained(
                                "microsoft/biogpt", cache_dir="/tmp/hf_cache")
        gpt_dim           = self.biogpt.config.hidden_size
        self.clip_project = nn.Linear(prefix_size, gpt_dim, bias=True)

    def generate_caption(self, prefix_embed, max_len=80, device="cuda"):
        tokenizer    = BioGptTokenizer.from_pretrained(
                           "microsoft/biogpt", cache_dir="/tmp/hf_cache")
        period_id    = tokenizer.encode(".", add_special_tokens=False)[0]
        eos_id       = tokenizer.eos_token_id
        bos_id       = tokenizer.bos_token_id

        with torch.no_grad():
            # Start with prefix + BOS token embedding
            prefix_emb = self.clip_project(prefix_embed).unsqueeze(1)  # [1, 1, 1024]
            bos_tensor = torch.tensor([[bos_id]], device=device)
            bos_emb    = self.biogpt.biogpt.embed_tokens(bos_tensor)   # [1, 1, 1024]
            emb        = torch.cat([prefix_emb, bos_emb], dim=1)       # [1, 2, 1024]

            tokens       = []
            period_count = 0

            for _ in range(max_len):
                out    = self.biogpt(inputs_embeds=emb)
                logits = out.logits[:, -1, :].clone()

                # suppress EOS for first 10 tokens to avoid immediate stopping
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
        caption = caption.rstrip("!?").strip()
        if caption and not caption.endswith("."):
            caption += "."
        return caption

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading BioGPT model...")
    model = DeCapBioGPT(prefix_size=768).to(device)
    state = torch.load(args.weights, map_location=device)
    model.load_state_dict(state)
    model.eval()

    print("Loading DINOv2...")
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

            with torch.no_grad():
                feats    = dino.get_intermediate_layers(tensor, n=1, return_class_token=False)[0]
                avg_feat = feats.mean(dim=1).float()

            caption = model.generate_caption(avg_feat, device=device)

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
