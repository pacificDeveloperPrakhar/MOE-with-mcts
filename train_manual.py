# Train your decoder on the small manual dataset (fen, move, win_prob).
# The model classes are copied from moe.ipynb. Every change to your code
# is marked with "# FIX:" so you can see exactly what changed and why.
#
# Usage: python train_manual.py [manual_dataset.csv]

import math
import sys

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Your classes from moe.ipynb
# ---------------------------------------------------------------------------

class Attention(nn.Module):
    def __init__(self,input_embed:int,num_head:int,sen_len:int,dropout:int,residual_dropout:int,num_batches,bias = False,masked = False):
        super(Attention,self).__init__()
        self.input_embed = input_embed
        self.num_head = num_head
        self.head_embed = input_embed // num_head
        self.attn_dropout = nn.Dropout(dropout)
        self.residual_dropout = nn.Dropout(residual_dropout)
        self.projection = nn.Linear(input_embed,input_embed,bias)
        self.sen_len = sen_len
        self.B = num_batches
        self.masked = masked
        self.attn = nn.Linear(input_embed,3*input_embed,bias)
        #(1,1,S,D)
        self.register_buffer('mask',torch.tril(torch.ones(sen_len,sen_len)).unsqueeze(dim = 0).unsqueeze(dim = 0))

    def forward(self,X):
        B = X.size(0)  # FIX: use the real batch size of X (self.B was fixed to 1, so any batch > 1 crashed)
        #all the k,q,v and the each head combined colum wise
        attn_vectors = self.attn(X)   # B , T , (K+Q+V)*numbe of head
        k,q,v = attn_vectors.split(self.input_embed, dim = -1)
        #make the k,q,v as per head
        k = k.view(B,self.sen_len,self.num_head,self.input_embed // self.num_head).permute(0,2,1,3).contiguous() # (B,sen_len,num_heads,embed_per_head)->(B,num_heads, sen_len , embed_per_head)
        q = q.view(B,self.sen_len,self.num_head,self.input_embed // self.num_head).permute(0,2,1,3).contiguous() # (B,sen_len,num_heads,embed_per_head)->(B,num_heads, sen_len , embed_per_head)
        v = v.view(B,self.sen_len,self.num_head,self.input_embed // self.num_head).permute(0,2,1,3).contiguous() # (B,sen_len,num_heads,embed_per_head)->(B,num_heads, sen_len , embed_per_head)

        attn_score = torch.matmul(q,k.transpose(-1,-2)) / math.sqrt(self.head_embed) #(B,H,sen_len,sen_len)

        if self.masked:
          attn_score = attn_score.masked_fill(self.mask[:,:,:self.sen_len,:self.sen_len]==0, torch.tensor(float('-inf')))

        attn_score = F.softmax(attn_score,dim = -1)

        attn_score = self.attn_dropout(attn_score)

        #now calculate the output vector
        #(B,H,T,T) * (B,H,T,d)

        res_vec = torch.matmul(attn_score ,v)
        #(B,H,T,d) this is how the result vector arranged
        #(B,H,T,d)-> (B,T,H,d) -> (B,T,D)
        res_vec = res_vec.permute(0,2,1,3).contiguous().view(B,self.sen_len,self.input_embed)  # FIX: B instead of self.B
        return self.residual_dropout(self.projection(res_vec))


class FFN(nn.Module):
  def __init__(self,embed_input:int,activation,dropout,bias = False):
    super(FFN,self).__init__()
    self.embed_input = embed_input
    self.linear1 = nn.Linear(embed_input,4*embed_input,bias)
    self.activation = activation()
    self.linear2 = nn.Linear(4*embed_input,embed_input,bias)
    self.dropout = nn.Dropout(dropout)
  def forward(self,X):
    return self.dropout(nn.Sequential(self.linear1,self.activation,self.linear2)(X))


class DecoderOnlyBlock(nn.Module):
  def __init__(self,input_embed,num_head,sen_len,dropout,residual_dropout,activation,bias = False):
    super(DecoderOnlyBlock,self).__init__()
    self.attention = Attention(input_embed,num_head,sen_len,dropout,residual_dropout,1,bias,masked = True)
    self.ffn = FFN(input_embed,activation,dropout,bias)
    self.normalize_features = nn.LayerNorm(input_embed)
    self.normalize_features2 = nn.LayerNorm(input_embed)
  def forward(self,X):
    output_attn = self.attention(X)+X
    normalised_ouput_attn = self.normalize_features(output_attn)
    output_ffn = self.ffn(normalised_ouput_attn)
    return self.normalize_features2(output_ffn+normalised_ouput_attn)


class PositionalEmbedding(nn.Module):
  def __init__(self,input_embed,sen_len):
    super(PositionalEmbedding,self).__init__()
    pos = torch.arange(sen_len).unsqueeze(1)                                              # (S,1)
    div = torch.exp(torch.arange(0,input_embed,2) * (-math.log(10000.0)/input_embed))     # (D/2,)
    pe = torch.zeros(sen_len,input_embed)                                                 # (S,D)
    pe[:,0::2] = torch.sin(pos*div)    # even columns
    pe[:,1::2] = torch.cos(pos*div)    # odd columns
    self.register_buffer('pe',pe.unsqueeze(0))                                            # (1,S,D)
  def forward(self,X):                 # X: (B,T,D)
    T = X.size(1)
    return X + self.pe[:,:T,:]         # (1,T,D) broadcasts over B


class Decoder(nn.Module):
  # FIX: added vocab_size, because nn.Embedding needs to know how many different tokens exist
  def __init__(self,vocab_size,input_embed,B:int,num_head,sen_len,dropout,residual_dropout,activation,bias = False):
    super(Decoder,self).__init__()
    self.input_embed = input_embed
    self.B = B   # here B = number of decoder blocks (not batch size)
    self.positonal_embedding = PositionalEmbedding(input_embed,sen_len)
    # FIX: nn.Sequential instead of nn.ModuleList. ModuleList only stores layers and
    # takes ONE list; Sequential stores them AND runs them one after another.
    self.transformer = nn.Sequential(
        nn.Embedding(vocab_size,input_embed),   # FIX: Embedding(number_of_tokens, embed_size)
        self.positonal_embedding,
        nn.LayerNorm(input_embed),
        nn.Dropout(dropout),
        *[DecoderOnlyBlock(input_embed,num_head,sen_len,dropout,residual_dropout,activation,bias) for _ in range(B)],  # FIX: unpack the blocks with *
        nn.LayerNorm(input_embed)
    )
  def forward(self,X):
    return self.transformer(X)   # FIX: call the Sequential directly


# ---------------------------------------------------------------------------
# New: tokenizer, output head, data, training loop
# ---------------------------------------------------------------------------

# Every (fen, move) pair becomes exactly 76 characters, one token per character:
#   64 board squares + 1 side to move + 4 castling + 2 en passant + 5 move
SEN_LEN = 76
VOCAB = sorted(set(".pnbrqkPNBRQKw" + "abcdefgh" + "12345678"))
CHAR_TO_ID = {c: i for i, c in enumerate(VOCAB)}

def tokenize(fen, move):
    board, side, castling, ep = fen.split()[:4]
    for d in "12345678":
        board = board.replace(d, "." * int(d))      # "3" -> "..." (empty squares)
    board = board.replace("/", "")                    # 64 chars
    castling = castling.replace("-", "").ljust(4, ".")
    ep = ep.replace("-", "").ljust(2, ".")
    text = board + side + castling + ep + move.ljust(5, ".")
    assert len(text) == SEN_LEN, (fen, move, len(text))
    return [CHAR_TO_ID[c] for c in text]


class MoveScorer(nn.Module):
  # Your Decoder + one number per (board, move): "how good is this move".
  # The causal mask means only the LAST token has seen every other token,
  # so we read the answer from the last token.
  def __init__(self,decoder,input_embed):
    super(MoveScorer,self).__init__()
    self.decoder = decoder
    self.head = nn.Linear(input_embed,1)
  def forward(self,X):
    h = self.decoder(X)               # (B,T,D)
    return self.head(h[:,-1,:]).squeeze(-1)   # (B,) one logit per move


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "manual_dataset.csv"
    df = pd.read_csv(path)
    X = torch.tensor([tokenize(f, m) for f, m in zip(df.fen, df.move)])
    y = torch.tensor(df.win_prob.values, dtype=torch.float32)

    # split by POSITION, not by row, so the same board never sits in both sets
    torch.manual_seed(0)
    fens = df.fen.unique()
    perm = torch.randperm(len(fens))
    val_fens = set(fens[perm[: max(1, len(fens) // 6)].tolist()])
    is_val = torch.tensor([f in val_fens for f in df.fen])
    Xtr, ytr, Xva, yva = X[~is_val], y[~is_val], X[is_val], y[is_val]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    input_embed, num_blocks, num_head = 256, 12, 8
    decoder = Decoder(len(VOCAB), input_embed, num_blocks, num_head, SEN_LEN,
                      dropout=0.1, residual_dropout=0.1, activation=nn.GELU)
    model = MoveScorer(decoder, input_embed).to(device)
    print(f"device: {device} | params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    print(f"train rows: {len(ytr)} | val rows: {len(yva)}")

    loss_fn = nn.BCEWithLogitsLoss()   # logit vs. win probability (0..1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    # baseline: always guess the average win_prob. The model must beat this.
    base = ytr.mean()
    base_loss = loss_fn(torch.logit(base.clamp(1e-4, 1 - 1e-4)).expand_as(yva), yva).item()
    print(f"baseline val loss (always guess the mean): {base_loss:.4f}")

    batch_size, epochs = 32, 30
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(ytr))
        total = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            xb, yb = Xtr[idx].to(device), ytr[idx].to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xva.to(device)), yva.to(device)).item()
        if epoch == 1 or epoch % 5 == 0:
            print(f"epoch {epoch:>2} | train loss {total/len(ytr):.4f} | val loss {val_loss:.4f}")

    # show a few predictions next to the Stockfish labels
    model.eval()
    with torch.no_grad():
        pred = torch.sigmoid(model(Xva[:8].to(device))).cpu()
    val_df = df[is_val.numpy()].head(8)
    print("\nmove    stockfish  model")
    for (_, r), p in zip(val_df.iterrows(), pred):
        print(f"{r.move:<7} {r.win_prob:>9.3f}  {p.item():.3f}")

    torch.save(model.state_dict(), "move_scorer.pt")
    print("\nsaved weights to move_scorer.pt")


if __name__ == "__main__":
    main()
