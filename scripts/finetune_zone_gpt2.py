
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer, GPT2LMHeadModel, get_linear_schedule_with_warmup
from torch.optim import AdamW
from tqdm import tqdm
import os, argparse

class ZoneAwareDeCap(nn.Module):
    def __init__(self, prefix_size=768):
        super().__init__()
        self.gpt = GPT2LMHeadModel.from_pretrained("gpt2")
        gpt_dim  = self.gpt.transformer.wte.weight.shape[1]  # 768

        # Separate projection for each zone
        self.core_proj     = nn.Linear(prefix_size, gpt_dim, bias=True)
        self.boundary_proj = nn.Linear(prefix_size, gpt_dim, bias=True)
        self.margin_proj   = nn.Linear(prefix_size, gpt_dim, bias=True)

        # Learnable zone weights
        self.zone_weights = nn.Parameter(torch.ones(3) / 3)

    def fuse_zones(self, core, boundary, margin):
        weights = torch.softmax(self.zone_weights, dim=0)
        core_e     = self.core_proj(core)
        boundary_e = self.boundary_proj(boundary)
        margin_e   = self.margin_proj(margin)
        fused = weights[0]*core_e + weights[1]*boundary_e + weights[2]*margin_e
        return fused.unsqueeze(1)  # [B, 1, 768]

    def forward(self, core, boundary, margin, tokens):
        emb_text   = self.gpt.transformer.wte(tokens)
        prefix_emb = self.fuse_zones(core, boundary, margin)
        emb_cat    = torch.cat([prefix_emb, emb_text], dim=1)
        labels     = torch.cat([
            torch.full((tokens.shape[0], 1), -100,
                       dtype=torch.long, device=tokens.device),
            tokens
        ], dim=1)
        return self.gpt(inputs_embeds=emb_cat, labels=labels)

    def generate_caption(self, core, boundary, margin, max_len=60, device="cuda"):
        tokenizer    = GPT2Tokenizer.from_pretrained("gpt2")
        period_id    = tokenizer.encode(".")[0]
        exclaim_id   = tokenizer.encode("!")[0]
        question_id  = tokenizer.encode("?")[0]

        with torch.no_grad():
            emb          = self.fuse_zones(core, boundary, margin)
            tokens       = []
            period_count = 0

            for _ in range(max_len):
                out    = self.gpt(inputs_embeds=emb)
                logits = out.logits[:, -1, :].clone()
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

        caption = tokenizer.decode(tokens).strip().rstrip("!?").strip()
        if caption and not caption.endswith("."):
            caption += "."
        return caption

class ZoneDataset(Dataset):
    def __init__(self, pt_path, max_len=40):
        data           = torch.load(pt_path)
        self.anns      = data["annotations"]
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.max_len   = max_len

    def __len__(self): return len(self.anns)

    def __getitem__(self, idx):
        ann      = self.anns[idx]
        core     = ann["core_feat"].float()
        boundary = ann["boundary_feat"].float()
        margin   = ann["margin_feat"].float()
        tokens   = self.tokenizer.encode(ann["caption"])
        tokens   = tokens[:self.max_len]
        pad      = self.max_len - len(tokens)
        tokens   = torch.tensor(tokens + [0]*pad, dtype=torch.long)
        return core, boundary, margin, tokens

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = ZoneDataset(args.train_data)
    val_ds   = ZoneDataset(args.val_data)
    train_dl = DataLoader(train_ds, batch_size=args.bs, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=args.bs, shuffle=False)

    model = ZoneAwareDeCap(prefix_size=768).to(device)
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
        for core, boundary, margin, tokens in pbar:
            core, boundary, margin, tokens =                 core.to(device), boundary.to(device),                 margin.to(device), tokens.to(device)
            optimizer.zero_grad()
            out  = model(core, boundary, margin, tokens)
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
            for core, boundary, margin, tokens in val_dl:
                core, boundary, margin, tokens =                     core.to(device), boundary.to(device),                     margin.to(device), tokens.to(device)
                out = model(core, boundary, margin, tokens)
                val_loss += out.loss.item()
        avg_val = val_loss / len(val_dl)

        print(f"Epoch {epoch+1:03d} | train_loss: {avg_train:.4f} | val_loss: {avg_val:.4f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(),
                       os.path.join(args.out_dir, f"{args.prefix}_best.pt"))
            print(f"  Best model saved (val_loss={avg_val:.4f})")

        if (epoch+1) % args.save_every == 0:
            torch.save(model.state_dict(),
                       os.path.join(args.out_dir, f"{args.prefix}-{epoch:03d}.pt"))

    torch.save(model.state_dict(),
               os.path.join(args.out_dir, f"{args.prefix}_final.pt"))
    print(f"Training complete. Best val loss: {best_val_loss:.4f}")

    # Print learned zone weights
    weights = torch.softmax(model.zone_weights, dim=0)
    print(f"Learned zone weights:")
    print(f"  Core     : {weights[0].item():.4f}")
    print(f"  Boundary : {weights[1].item():.4f}")
    print(f"  Margin   : {weights[2].item():.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data",  required=True)
    parser.add_argument("--val_data",    required=True)
    parser.add_argument("--out_dir",     default="/DATA/ossn_zone_model")
    parser.add_argument("--prefix",      default="ossn_zone")
    parser.add_argument("--epochs",      type=int,   default=100)
    parser.add_argument("--save_every",  type=int,   default=100)
    parser.add_argument("--bs",          type=int,   default=16)
    parser.add_argument("--lr",          type=float, default=2e-5)
    args = parser.parse_args()
    train(args)
