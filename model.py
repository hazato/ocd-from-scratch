# model.py - Recognizer 2026: ConvStem + Transformer(RMSNorm, RoPE 2D, QK-norm, SwiGLU) + FRM rut gon + CTC
import torch 
import torch.nn as nn 
import torch.nn.functional as F 


class ConvStem(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                in_channels = 1, out_channels = dim // 2, 
                kernel_size = 3, stride = 2, padding = 1
            ),
            nn.BatchNorm2d(dim // 2), nn.GELU(),
            nn.Conv2d(
                in_channels = dim // 2, out_channels = dim,
                kernel_size = 3, stride = 2, padding = 1
            ), 
            nn.BatchNorm2d(dim), nn.GELU(),
            # chi nen chieu cao:
            nn.Conv2d(
                in_channels = dim, out_channels = dim,
                kernel_size = 3, stride = (2,1), padding = 1
            ), 
            nn.BatchNorm2d(dim), nn.GELU(),
        )
    
    def forward(self, x):
        return self.net(x) #output: 128 x 4 x 32

class RMSNorm(nn.Module):
    def __init__(self, dim, eps = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        rms = x.pow(2).mean(-1, keepdim = True).add(self.eps).sqrt()
        return x / rms * self.weight

def rope_2d(H, W, head_dim, base=100.0):
    q = head_dim // 4
    freqs = 1.0 / base ** (torch.arange(q).float() / q)
    rows = torch.arange(H).repeat_interleave(W).float()
    cols = torch.arange(W).repeat(H).float()
    ang = torch.cat([rows[:, None] * freqs, cols[:, None] * freqs], dim=-1)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)



class Attention(nn.Module):
    def __init__(self, dim, heads = 4):
        super().__init__()
        self.heads = heads 
        self.qkv = nn.Linear(dim, 3 * dim, bias = False)
        self.proj = nn.Linear(dim, dim, bias = False)
        self.q_norm = RMSNorm(dim // heads)
        self.k_norm = RMSNorm(dim // heads)

    def forward(self, x, cos, sin):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1,2).reshape(B, N, D))

class SwiGLU(nn.Module):
    def __init__(self, dim, mult = 8/3):
        super().__init__()
        hidden = int(dim * mult) // 8 * 8
        self.w1 = nn.Linear(dim, hidden, bias = False)
        self.w2 = nn.Linear(hidden, dim, bias=False)   
        self.w3 = nn.Linear(dim, hidden, bias=False)   

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1, self.attn = RMSNorm(dim), Attention(dim, heads= heads)
        self.norm2, self.mlp = RMSNorm(dim), SwiGLU(dim)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))

class FRM(nn.Module):
    """Feature Rearrangement rut gon: moi cot chon 'dong quan trong' bang softmax theo chieu cao."""
    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)
        self.mix = nn.Linear(dim, dim)

    def forward(self, x):                      # x: (B, H, W, D)
        a = self.score(x).softmax(dim=1)       # (B, H, W, 1)
        return self.mix((a * x).sum(dim=1))    # (B, W, D)

class TransformerCTC(nn.Module):
    def __init__(self, vocab_size, dim=128, depth=6, heads=4):
        super().__init__()
        self.stem = ConvStem(dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = RMSNorm(dim)
        self.frm = FRM(dim)
        self.head = nn.Linear(dim, vocab_size)
        self.heads = heads

    def forward(self, x):                      # x: (B, 1, 32, 128)
        f = self.stem(x)                       # (B, D, 4, 32)
        B, D, H, W = f.shape
        t = f.flatten(2).transpose(1, 2)       # (B, H*W, D)
        cos, sin = rope_2d(H, W, D // self.heads)
        cos, sin = cos.to(x.device), sin.to(x.device)
        for blk in self.blocks:
            t = blk(t, cos, sin)
        t = self.norm(t).view(B, H, W, D)
        seq = self.frm(t)                      # (B, W, D)
        return self.head(seq).log_softmax(-1).permute(1, 0, 2)   # (T, B, V)


if __name__ == "__main__":
    m = TransformerCTC(37)
    print(sum(p.numel() for p in m.parameters()), m(torch.randn(2, 1, 32, 128)).shape)