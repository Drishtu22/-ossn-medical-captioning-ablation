
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import BioGptTokenizer, BioGptForCausalLM, get_linear_schedule_with_warmup
from torch.optim import AdamW
from tqdm import tqdm
import os, argparse

class DeCapBioGPT(nn.Module):
    def __init__(self, prefix_size=768):
        super().__init__()
        self.biogpt       = BioGptForCausalLM.from_pretrained(
                                "microsoft/biogpt",
                                cache_dir="/tmp/hf_cache")
        gpt_dim           = self.biogpt.config.hidden_size  # 1024
        # Linear projection: DINOv2 768 → BioGPT 1024
        self.clip_project = nn.Linear(prefix_size, gpt_dim, bias=True)

    def forward(self, prefix, tokens, attention_mask):
        B = tokens.shape[0]
        # BOS token embedding
        bos_tensor = torch.zeros(B, 1, dtype=torch.long, device=tokens.device)  # BOS id=0
        bos_emb    = self.biogpt.biogpt.embed_tokens(bos_tensor)
        emb_text   = self.biogpt.biogpt.embed_tokens(tokens)
        prefix_emb = self.clip_project(prefix).unsqueeze(1)  # [B, 1, 1024]
        # Order: prefix + BOS + text
        emb_cat    = torch.cat([prefix_emb, bos_emb, emb_text], dim=1)
        labels     = torch.cat([
            torch.full((B, 2), -100, dtype=torch.long, device=tokens.device),
            tokens
        ], dim=1)
        # extend attention mask for prefix + BOS
        prefix_mask = torch.ones(B, 2, device=tokens.device)
        full_mask   = torch.cat([prefix_mask, attention_mask], dim=1)
        return self.biogpt(inputs_embeds=emb_cat, attention_mask=full_mask, labels=labels)

class OSSNDatasetBioGPT(Dataset):
    def __init__(self, pt_path, max_len=60):
        data           = torch.load(pt_path)
        self.anns      = data["annotations"]
        self.tokenizer = BioGptTokenizer.from_pretrained(
                             "microsoft/biogpt", cache_dir="/tmp/hf_cache")
        self.max_len   = max_len

    def __len__(self): return len(self.anns)

    def __getitem__(self, idx):
        ann    = self.anns[idx]
        feat   = ann["features"].float()
        enc    = self.tokenizer(
                     ann["caption"],
                     max_length=self.max_len,
                     padding="max_length",
                     truncation=True,
                     return_tensors="pt"
                 )
        tokens = enc["input_ids"].squeeze(0)
        mask   = enc["attention_mask"].squeeze(0)
        return feat, tokens, mask

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_dataset = OSSNDatasetBioGPT(args.train_data)
    val_dataset   = OSSNDatasetBioGPT(args.val_data)
    train_loader  = DataLoader(train_dataset, batch_size=args.bs, shuffle=True)
    val_loader    = DataLoader(val_dataset,   batch_size=args.bs, shuffle=False)

    model = DeCapBioGPT(prefix_size=768).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M")

    # Only train the projection layer + last 2 layers of BioGPT
    # Freeze most of BioGPT to avoid overfitting on 127 images
    for param in model.biogpt.parameters():
        param.requires_grad = False
    # Unfreeze last 2 transformer layers
    for layer in model.biogpt.biogpt.layers:
        for param in layer.parameters():
            param.requires_grad = True
    # Always train projection layer
    for param in model.clip_project.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable/1e6:.1f}M")

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.01
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps   = len(train_loader),
        num_training_steps = args.epochs * len(train_loader)
    )

    os.makedirs(args.out_dir, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(args.epochs):
        # Train
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [train]")
        for feat, tokens, mask in pbar:
            feat, tokens, mask = feat.to(device), tokens.to(device), mask.to(device)
            optimizer.zero_grad()
            out  = model(feat, tokens, mask)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_train = total_loss / len(train_loader)

        # Val
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for feat, tokens, mask in val_loader:
                feat, tokens, mask = feat.to(device), tokens.to(device), mask.to(device)
                out = model(feat, tokens, mask)
                val_loss += out.loss.item()
        avg_val = val_loss / len(val_loader)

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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data",          required=True)
    parser.add_argument("--val_data",            required=True)
    parser.add_argument("--out_dir",             default="/DATA/ossn_biogpt_model")
    parser.add_argument("--prefix",              default="ossn_biogpt")
    parser.add_argument("--epochs",   type=int,  default=100)
    parser.add_argument("--save_every",type=int, default=25)
    parser.add_argument("--bs",       type=int,  default=8)
    parser.add_argument("--lr",       type=float,default=2e-5)
    args = parser.parse_args()
    train(args)
