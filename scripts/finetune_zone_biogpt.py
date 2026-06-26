
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BioGptTokenizer, BioGptForCausalLM, get_linear_schedule_with_warmup
from torch.optim import AdamW
from tqdm import tqdm
import os, argparse

class ZoneAwareDeCapBioGPT(nn.Module):
    def __init__(self, prefix_size=768):
        super().__init__()
        self.biogpt        = BioGptForCausalLM.from_pretrained(
                                 "microsoft/biogpt", cache_dir="/tmp/hf_cache")
        gpt_dim            = self.biogpt.config.hidden_size  # 1024
        self.core_proj     = nn.Linear(prefix_size, gpt_dim, bias=True)
        self.boundary_proj = nn.Linear(prefix_size, gpt_dim, bias=True)
        self.margin_proj   = nn.Linear(prefix_size, gpt_dim, bias=True)
        self.zone_weights  = nn.Parameter(torch.ones(3) / 3)

    def fuse_zones(self, core, boundary, margin):
        weights    = torch.softmax(self.zone_weights, dim=0)
        core_e     = self.core_proj(core)
        boundary_e = self.boundary_proj(boundary)
        margin_e   = self.margin_proj(margin)
        fused      = weights[0]*core_e + weights[1]*boundary_e + weights[2]*margin_e
        return fused.unsqueeze(1)

    def forward(self, core, boundary, margin, tokens, attention_mask):
        B          = tokens.shape[0]
        bos_tensor = torch.zeros(B, 1, dtype=torch.long, device=tokens.device)
        bos_emb    = self.biogpt.biogpt.embed_tokens(bos_tensor)
        emb_text   = self.biogpt.biogpt.embed_tokens(tokens)
        prefix_emb = self.fuse_zones(core, boundary, margin)
        emb_cat    = torch.cat([prefix_emb, bos_emb, emb_text], dim=1)
        labels     = torch.cat([
            torch.full((B, 2), -100, dtype=torch.long, device=tokens.device),
            tokens
        ], dim=1)
        prefix_mask = torch.ones(B, 2, device=tokens.device)
        full_mask   = torch.cat([prefix_mask, attention_mask], dim=1)
        return self.biogpt(inputs_embeds=emb_cat, attention_mask=full_mask, labels=labels)

class ZoneDatasetBioGPT(Dataset):
    def __init__(self, pt_path, max_len=60):
        data           = torch.load(pt_path)
        self.anns      = data["annotations"]
        self.tokenizer = BioGptTokenizer.from_pretrained(
                             "microsoft/biogpt", cache_dir="/tmp/hf_cache")
        self.max_len   = max_len

    def __len__(self): return len(self.anns)

    def __getitem__(self, idx):
        ann      = self.anns[idx]
        core     = ann["core_feat"].float()
        boundary = ann["boundary_feat"].float()
        margin   = ann["margin_feat"].float()
        enc      = self.tokenizer(
                       ann["caption"],
                       max_length=self.max_len,
                       padding="max_length",
                       truncation=True,
                       return_tensors="pt"
                   )
        tokens = enc["input_ids"].squeeze(0)
        mask   = enc["attention_mask"].squeeze(0)
        return core, boundary, margin, tokens, mask

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = ZoneDatasetBioGPT(args.train_data)
    val_ds   = ZoneDatasetBioGPT(args.val_data)
    train_dl = DataLoader(train_ds, batch_size=args.bs, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=args.bs, shuffle=False)

    model = ZoneAwareDeCapBioGPT(prefix_size=768).to(device)

    # Unfreeze all BioGPT layers
    for param in model.biogpt.parameters():
        param.requires_grad = True

    print(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.1f}M")

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps   = len(train_dl),
        num_training_steps = args.epochs * len(train_dl)
    )

    os.makedirs(args.out_dir, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{args.epochs} [train]")
        for core, boundary, margin, tokens, mask in pbar:
            core, boundary, margin = core.to(device), boundary.to(device), margin.to(device)
            tokens, mask           = tokens.to(device), mask.to(device)
            optimizer.zero_grad()
            out  = model(core, boundary, margin, tokens, mask)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_train = total_loss / len(train_dl)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for core, boundary, margin, tokens, mask in val_dl:
                core, boundary, margin = core.to(device), boundary.to(device), margin.to(device)
                tokens, mask           = tokens.to(device), mask.to(device)
                out = model(core, boundary, margin, tokens, mask)
                val_loss += out.loss.item()
        avg_val = val_loss / len(val_dl)

        print(f"Epoch {epoch+1:03d} | train_loss: {avg_train:.4f} | val_loss: {avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(),
                       os.path.join(args.out_dir, f"{args.prefix}_best.pt"))
            print(f"  Best model saved (val_loss={avg_val:.4f})")

    torch.save(model.state_dict(),
               os.path.join(args.out_dir, f"{args.prefix}_final.pt"))
    print(f"Training complete. Best val loss: {best_val_loss:.4f}")

    weights = torch.softmax(model.zone_weights, dim=0)
    print(f"Learned zone weights:")
    print(f"  Core     : {weights[0].item():.4f}")
    print(f"  Boundary : {weights[1].item():.4f}")
    print(f"  Margin   : {weights[2].item():.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data",  required=True)
    parser.add_argument("--val_data",    required=True)
    parser.add_argument("--out_dir",     default="/DATA/ossn_zone_biogpt_model")
    parser.add_argument("--prefix",      default="ossn_zone_biogpt")
    parser.add_argument("--epochs",      type=int,   default=100)
    parser.add_argument("--bs",          type=int,   default=8)
    parser.add_argument("--lr",          type=float, default=2e-5)
    args = parser.parse_args()
    train(args)
