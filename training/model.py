# Your model classes from moe.ipynb. Changes to your code are marked "# FIX:"
# (bug fixes) or "# ADD:" (new options). Everything else is your code as-is.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class Moe(nn.Module):
  def __init__(self,input_embed,num_experts,top_k = 2,capacity_factor = 1.25,dropout = 0.2):
    super(Moe,self).__init__()
    self.num_experts = num_experts
    self.top_k = top_k
    self.capacity_factor = capacity_factor
    self.router = nn.Linear(input_embed,num_experts,bias = True)
    self.router_noise = nn.Linear(input_embed,num_experts,bias = False)
    self.input_ffn = nn.Parameter(torch.empty(num_experts,input_embed,input_embed*4))
    self.output_ffn = nn.Parameter(torch.empty(num_experts,4*input_embed,input_embed))
    nn.init.normal_(self.input_ffn, std = 0.02)
    nn.init.normal_(self.output_ffn, std = 0.02)
    self.activation = nn.GELU()
    self.dropout = nn.Dropout(dropout)

  def forward(self,X):
    B,T,D = X.shape
    X = X.view(B*T,D)
    N = B*T

    logits = self.router(X)
    if self.training:
      logits = logits + torch.randn_like(logits) * F.softplus(self.router_noise(X))

    weights, experts = torch.topk(logits, self.top_k, dim = -1)
    weights = F.softmax(weights, dim = -1)

    capacity = max(1, math.floor(self.capacity_factor * self.top_k * N / self.num_experts))

    one_hot = F.one_hot(experts, self.num_experts)
    one_hot = one_hot.permute(1,0,2).reshape(self.top_k*N, self.num_experts)
    seat = ((torch.cumsum(one_hot, dim = 0) - 1) * one_hot).sum(dim = -1)
    seat = seat.view(self.top_k, N).t()
    keep = seat < capacity

    tok = torch.arange(N, device = X.device).unsqueeze(1).expand(N, self.top_k)[keep]
    e = experts[keep]
    s = seat[keep]
    expert_in = X.new_zeros(self.num_experts, capacity, D)
    expert_in[e, s] = X[tok]

    h = torch.bmm(expert_in, self.input_ffn)
    h = self.activation(h)
    h = torch.bmm(h, self.output_ffn)
    h = self.dropout(h)

    out = X.new_zeros(N, D)
    out.index_add_(0, tok, weights[keep].unsqueeze(-1) * h[e, s])
    return out.view(B,T,D)


class DecoderOnlyBlock(nn.Module):
  # ADD: use_moe / num_experts / top_k. With use_moe=False this is exactly your block.
  def __init__(self,input_embed,num_head,sen_len,dropout,residual_dropout,activation,bias = False,use_moe = False,num_experts = 4,top_k = 2):
    super(DecoderOnlyBlock,self).__init__()
    self.attention = Attention(input_embed,num_head,sen_len,dropout,residual_dropout,1,bias,masked = True)
    if use_moe:
      self.ffn = Moe(input_embed,num_experts,top_k,dropout = dropout)   # ADD: MoE in place of the FFN
    else:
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
  # ADD: use_moe / num_experts / top_k, passed down to every block
  def __init__(self,vocab_size,input_embed,B:int,num_head,sen_len,dropout,residual_dropout,activation,bias = False,use_moe = False,num_experts = 4,top_k = 2):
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
        *[DecoderOnlyBlock(input_embed,num_head,sen_len,dropout,residual_dropout,activation,bias,use_moe,num_experts,top_k) for _ in range(B)],  # FIX: unpack the blocks with *
        nn.LayerNorm(input_embed)
    )
  def forward(self,X):
    return self.transformer(X)   # FIX: call the Sequential directly


class MoveScorer(nn.Module):
  # Your Decoder + one logit per (board, move): "how good is this move".
  # The causal mask means only the LAST token has seen every other token,
  # so the answer is read from the last token.
  def __init__(self,decoder,input_embed):
    super(MoveScorer,self).__init__()
    self.decoder = decoder
    self.head = nn.Linear(input_embed,1)
  def forward(self,X):
    h = self.decoder(X)                       # (B,T,D)
    return self.head(h[:,-1,:]).squeeze(-1)   # (B,) one logit per move


def build_model(cfg, vocab_size, sen_len):
    decoder = Decoder(vocab_size, cfg.input_embed, cfg.num_blocks, cfg.num_head, sen_len,
                      cfg.dropout, cfg.residual_dropout, nn.GELU,
                      use_moe=cfg.use_moe, num_experts=cfg.num_experts, top_k=cfg.top_k)
    return MoveScorer(decoder, cfg.input_embed)
