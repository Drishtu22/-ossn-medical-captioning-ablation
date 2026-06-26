import torch
import torch.nn as nn
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from pycocotools.coco import COCO
from PIL import Image
import json, os, argparse
from tqdm import tqdm

torch.hub.set_dir('/home/teaching/.cache/torch/hub')

class DeCap(nn.Module):
    def __init__(self, prefix_size=768):
        super().__init__()
        self.gpt          = GPT2LMHeadModel.from_pretrained('gpt2')
        gpt_dim           = self.gpt.transformer.wte.weight.shape[1]
        self.clip_project = nn.Linear(prefix_size, gpt_dim, bias=True)

    def generate_caption(self, prefix_embed, max_len=60, device='cuda'):
        self.eval()
        tokenizer    = GPT2Tokenizer.from_pretrained('gpt2')
        period_id    = tokenizer.encode('.')[0]
        exclaim_id   = tokenizer.encode('!')[0]
        question_id  = tokenizer.encode('?')[0]

        with torch.no_grad():
            prefix_emb  = self.clip_project(prefix_embed).unsqueeze(1)
            emb         = prefix_emb
            tokens      = []
            period_count= 0

            for _ in range(max_len):
                out    = self.gpt(inputs_embeds=emb)
                logits = out.logits[:, -1, :].clone()

                # suppress exclamation and question marks
                logits[0, exclaim_id]  = -1e9
                logits[0, question_id] = -1e9

                next_token = torch.argmax(logits, dim=-1)
                tok_id     = next_token.item()

                if tok_id == tokenizer.eos_token_id:
                    break

                tokens.append(tok_id)

                if tok_id == period_id:
                    period_count += 1
                    if period_count >= 2:
                        break

                tok_emb = self.gpt.transformer.wte(next_token.unsqueeze(0))
                emb     = torch.cat([emb, tok_emb], dim=1)

            caption = tokenizer.decode(tokens).strip()
            caption = caption.rstrip('!?').strip()
            if caption and not caption.endswith('.'):
                caption = caption + '.'
            return caption

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    model = DeCap(prefix_size=768).to(device)
    state = torch.load(args.weights, map_location=device)
    model.load_state_dict(state)
    model.eval()
    print(f"Loaded weights from {args.weights}")

    dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14_reg')
    dino = dino.to(device).eval()

    from torchvision import transforms
    transform = transforms.Compose([
        transforms.Resize(518, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(518),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])

    gt_coco      = COCO(args.ann_file)
    predictions  = {"images": [], "annotations": [], "categories": [{"id":1,"name":"caption"}]}
    ann_id       = 1

    for img_info in tqdm(gt_coco.imgs.values(), desc="Generating captions"):
        img_path = os.path.join(args.image_dir, img_info['file_name'])
        try:
            img    = Image.open(img_path).convert('RGB')
            tensor = transform(img).unsqueeze(0).to(device)

            with torch.no_grad():
                feats    = dino.get_intermediate_layers(tensor, n=1, return_class_token=False)[0]
                avg_feat = feats.mean(dim=1).float()

            caption = model.generate_caption(avg_feat, device=device)

            predictions["images"].append({"id": img_info['id'], "file_name": img_info['file_name']})
            predictions["annotations"].append({
                "id": ann_id, "image_id": img_info['id'],
                "category_id": 1, "caption": caption
            })
            ann_id += 1

        except Exception as e:
            print(f"  ERROR {img_info['file_name']}: {e}")

    with open(args.output, 'w') as f:
        json.dump(predictions, f, indent=2)

    print(f"\nDone! {len(predictions['annotations'])} captions saved to {args.output}")
    print("\nSample captions:")
    for ann in predictions['annotations'][:3]:
        print(f"  {ann['caption']}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights',   required=True)
    parser.add_argument('--ann_file',  required=True)
    parser.add_argument('--image_dir', required=True)
    parser.add_argument('--output',    required=True)
    args = parser.parse_args()
    main(args)
