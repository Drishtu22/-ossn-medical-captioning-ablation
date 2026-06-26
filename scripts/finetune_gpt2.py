import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer, GPT2LMHeadModel, get_linear_schedule_with_warmup
from torch.optim import AdamW
from tqdm import tqdm
import os, argparse

class DeCap(nn.Module):
    def __init__(self, prefix_size=768):
        super().__init__()
        self.gpt        = GPT2LMHeadModel.from_pretrained('gpt2')
        gpt_dim         = self.gpt.transformer.wte.weight.shape[1]  # 768
        self.clip_project = nn.Linear(prefix_size, gpt_dim, bias=True)

    def forward(self, prefix, tokens):
        emb_text   = self.gpt.transformer.wte(tokens)
        prefix_emb = self.clip_project(prefix).unsqueeze(1)  # [B, 1, 768]
        emb_cat    = torch.cat([prefix_emb, emb_text], dim=1)
        labels     = torch.cat([torch.full((tokens.shape[0], 1), -100,
                     dtype=torch.long, device=tokens.device), tokens], dim=1)
        return self.gpt(inputs_embeds=emb_cat, labels=labels)

class OSSNDataset(Dataset):
    def __init__(self, pt_path, max_len=40):
        data           = torch.load(pt_path)
        self.anns      = data['annotations']
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        self.max_len   = max_len

    def __len__(self): return len(self.anns)

    def __getitem__(self, idx):
        ann    = self.anns[idx]
        feat   = ann['features'].float()
        tokens = self.tokenizer.encode(ann['caption'])
        tokens = tokens[:self.max_len]
        pad    = self.max_len - len(tokens)
        tokens = torch.tensor(tokens + [0]*pad, dtype=torch.long)
        return feat, tokens

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    train_dataset = OSSNDataset(args.train_data)
    val_dataset   = OSSNDataset(args.val_data)
    train_loader  = DataLoader(train_dataset, batch_size=args.bs, shuffle=True, drop_last=False)
    val_loader    = DataLoader(val_dataset,   batch_size=args.bs, shuffle=False)

    model = DeCap(prefix_size=768).to(device)

    # Load pretrained COCO decoder weights
    if args.pretrained_weights and os.path.exists(args.pretrained_weights):
        print(f"Loading pretrained weights from {args.pretrained_weights}")
        state      = torch.load(args.pretrained_weights, map_location='cpu')
        model_state= model.state_dict()
        matched    = {k: v for k, v in state.items()
                      if k in model_state and v.shape == model_state[k].shape}
        model_state.update(matched)
        model.load_state_dict(model_state)
        print(f"Loaded {len(matched)}/{len(model_state)} layers")

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps   = len(train_loader),
        num_training_steps = args.epochs * len(train_loader)
    )

    os.makedirs(args.out_dir, exist_ok=True)
    best_val_loss = float('inf')

    for epoch in range(args.epochs):
        # --- Train ---
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [train]")
        for feat, tokens in pbar:
            feat, tokens = feat.to(device), tokens.to(device)
            optimizer.zero_grad()
            out  = model(feat, tokens)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_train = total_loss / len(train_loader)

        # --- Val ---
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for feat, tokens in val_loader:
                feat, tokens = feat.to(device), tokens.to(device)
                out = model(feat, tokens)
                val_loss += out.loss.item()
        avg_val = val_loss / len(val_loader)

        print(f"Epoch {epoch+1:03d} | train_loss: {avg_train:.4f} | val_loss: {avg_val:.4f}")

        # Save best + periodic checkpoints
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(),
                       os.path.join(args.out_dir, f"{args.prefix}_best.pt"))
            print(f"  ✓ Best model saved (val_loss={avg_val:.4f})")

        if (epoch+1) % args.save_every == 0:
            torch.save(model.state_dict(),
                       os.path.join(args.out_dir, f"{args.prefix}-{epoch:03d}.pt"))

    # Save final
    torch.save(model.state_dict(),
               os.path.join(args.out_dir, f"{args.prefix}_final.pt"))
    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved to {args.out_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_data',         required=True)
    parser.add_argument('--val_data',           required=True)
    parser.add_argument('--out_dir',            default='/DATA/ossn_finetuned_model')
    parser.add_argument('--prefix',             default='ossn_decap')
    parser.add_argument('--pretrained_weights', default=None)
    parser.add_argument('--epochs',   type=int,   default=100)
    parser.add_argument('--save_every',type=int,  default=25)
    parser.add_argument('--bs',       type=int,   default=16)
    parser.add_argument('--lr',       type=float, default=2e-5)
    args = parser.parse_args()
    train(args)
