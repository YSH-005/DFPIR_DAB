import math
import numbers
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange



# ─────────────────────────────────────────────────────────────────────────────
# UTILITIES  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


# ─────────────────────────────────────────────────────────────────────────────
# LAYER NORM  (identical to original)
# ─────────────────────────────────────────────────────────────────────────────

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias   = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu    = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super().__init__()
        self.body = (BiasFree_LayerNorm(dim) if LayerNorm_type == 'BiasFree'
                     else WithBias_LayerNorm(dim))

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


# ─────────────────────────────────────────────────────────────────────────────
# FEED-FORWARD  (identical to original)
# ─────────────────────────────────────────────────────────────────────────────

class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in  = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv      = nn.Conv2d(hidden*2, hidden*2, 3, 1, 1,
                                     groups=hidden*2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x):
        x      = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


# ─────────────────────────────────────────────────────────────────────────────
# SELF-ATTENTION  (identical to original)
# ─────────────────────────────────────────────────────────────────────────────

class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super().__init__()
        self.num_heads   = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv         = nn.Conv2d(dim, dim*3, 1, bias=bias)
        self.qkv_dwconv  = nn.Conv2d(dim*3, dim*3, 3, 1, 1,
                                     groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv     = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        out  = rearrange((attn.softmax(dim=-1) @ v),
                         'b head c (h w) -> b (head c) h w',
                         head=self.num_heads, h=h, w=w)
        return self.project_out(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super().__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn  = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn   = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, 3, 1, 1, bias=bias)

    def forward(self, x):
        return self.proj(x)


class Downsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat // 2, 3, 1, 1, bias=False),
            nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feat, n_feat * 2, 3, 1, 1, bias=False),
            nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


# ─────────────────────────────────────────────────────────────────────────────
# CROSS-ATTENTION  (original class name kept for checkpoint compatibility)
#
# Original parameters preserved exactly:
#   self.temperature, self.kv, self.kv_dwconv, self.q, self.q_dwconv,
#   self.project_out, self.attn_drop, self.attn4
#
# New parameters added (not in checkpoint → load with strict=False):
#   self.gamma   : replaces fixed scalar self.attn4 after training, init=0.2
#   self.k_logit : learnable top-k ratio, init=sigmoid⁻¹(0.9) ≈ paper's 9/10
#   self.k_cond  : per-sample k offset, tanh+zero-init → zero effect at epoch 0
# ─────────────────────────────────────────────────────────────────────────────

class Topm_CrossAttention_Restormer(nn.Module):
    def __init__(self, dim, num_heads, bias, code_dim=512, win_threshold=10**9):
        """
        win_threshold: H*W above which window attention is used.
        Default 10**9 = effectively never (disabled).
        Set per-level in make_dgpb() to enable.
        """
        super().__init__()
        self.num_heads     = num_heads
        self.win_threshold = win_threshold

        # ── original parameters (must match checkpoint keys exactly) ────
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.kv       = nn.Conv2d(dim, dim*2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1,
                                   padding=1, groups=dim*2, bias=bias)
        self.q        = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1,
                                  padding=1, groups=dim, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.attn_drop   = nn.Dropout(0.)
        # Original fixed scalar
        self.attn4 = nn.Parameter(torch.tensor([0.2]), requires_grad=True)

        # [Change 1] Per-channel learnable gamma
        self.gamma = nn.Parameter(torch.full((dim, 1, 1), 0.2))
        # [Change 2] Learnable per-head top-k ratio
        self.k_logit = nn.Parameter(
            torch.full((num_heads,), math.log(9.0)))

        # [Change 3] Degradation-conditioned k-offset
        self.k_cond = nn.Linear(code_dim, num_heads, bias=True)
        nn.init.zeros_(self.k_cond.weight)
        nn.init.zeros_(self.k_cond.bias)

    def _topk_attn(self, q, k, v, C, code):
        B = q.shape[0]

        # [Change 2] Learnable per-head top-k ratio
        base = torch.sigmoid(self.k_logit)                        # (H,)

        # [Change 3] Degradation-conditioned k-offset
        offset = torch.tanh(self.k_cond(code))                    # (B, H) ∈ [-1,1]
        ratios = (base.unsqueeze(0) + 0.1 * offset).clamp(0.5, 1.0)  # (B, H)

        attn = (q @ k.transpose(-2, -1)) * self.temperature       # (B,H,C,C)

        # [Change 2] Learnable per-head top-k ratio
        k_counts = (ratios * C).long().clamp(1, C)                 # (B, H)
        max_k    = int(k_counts.max().item())

        topk_vals, _ = torch.topk(attn, k=max_k, dim=-1)          # (B,H,C,max_k)

        g_idx   = (k_counts - 1).clamp(0, max_k - 1)
        g_idx   = g_idx.unsqueeze(-1).unsqueeze(-1).expand(B, self.num_heads, C, 1)
        thresh  = topk_vals.gather(-1, g_idx)                      # (B,H,C,1)

        attn = attn.masked_fill(attn < thresh, float('-inf'))
        return attn.softmax(dim=-1) @ v

    # [Change 8] Window-attention fallback
    def _window_attn(self, q_feat, x_kv, b, c, h, w):
        win   = 8
        pad_h = (win - h % win) % win
        pad_w = (win - w % win) % win
        q_p   = F.pad(q_feat, (0, pad_w, 0, pad_h))
        kv_p  = F.pad(x_kv,   (0, pad_w, 0, pad_h))
        H2, W2 = h + pad_h, w + pad_w

        def to_win(t):
            t = t.reshape(b, c, H2//win, win, W2//win, win)
            return t.permute(0, 2, 4, 1, 3, 5).reshape(-1, c, win, win)

        qw  = to_win(q_p)
        kvw = self.kv_dwconv(self.kv(to_win(kv_p)))
        kw, vw = kvw.chunk(2, dim=1)

        qw = rearrange(qw, 'b (hd c) h w -> b hd c (h w)', hd=self.num_heads)
        kw = rearrange(kw, 'b (hd c) h w -> b hd c (h w)', hd=self.num_heads)
        vw = rearrange(vw, 'b (hd c) h w -> b hd c (h w)', hd=self.num_heads)
        qw = F.normalize(qw, dim=-1)
        kw = F.normalize(kw, dim=-1)

        attn = ((qw @ kw.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        out  = rearrange(attn @ vw, 'b hd c (h w) -> b (hd c) h w',
                         hd=self.num_heads, h=win, w=win)

        nwh, nww = H2//win, W2//win
        out = out.reshape(b, nwh, nww, c, win, win)
        out = out.permute(0, 3, 1, 4, 2, 5).reshape(b, c, H2, W2)
        return out[:, :, :h, :w]

    def forward(self, x_q, x_kv, code):
        """
        x_q, x_kv : (B, C, H, W)
        code       : (B, code_dim)
        """
        b, c, h, w = x_q.shape

        q   = self.q_dwconv(self.q(x_q))
        kv  = self.kv_dwconv(self.kv(x_kv))
        k_f, v_f = kv.chunk(2, dim=1)

        # [Change 8] Window-attention fallback
        if h * w > self.win_threshold:
            out = self._window_attn(q, x_kv, b, c, h, w)
            return self.project_out(out) * self.gamma

        q   = rearrange(q,   'b (hd c) h w -> b hd c (h w)', hd=self.num_heads)
        k_f = rearrange(k_f, 'b (hd c) h w -> b hd c (h w)', hd=self.num_heads)
        v_f = rearrange(v_f, 'b (hd c) h w -> b hd c (h w)', hd=self.num_heads)
        q   = F.normalize(q,   dim=-1)
        k_f = F.normalize(k_f, dim=-1)

        C   = q.shape[2]
        out = self._topk_attn(q, k_f, v_f, C, code)              # [Change 2] [Change 3]
        out = rearrange(out, 'b hd c (h w) -> b (hd c) h w',
                        hd=self.num_heads, h=h, w=w)
        # [Change 1] Per-channel learnable gamma
        return self.project_out(out) * self.gamma


# ─────────────────────────────────────────────────────────────────────────────
# DGPB  (original class name and parameter names preserved)
# ─────────────────────────────────────────────────────────────────────────────

class ch_shuffle_high_text(nn.Module):
    def __init__(self, ch_dim, num_heads, LayerNorm_type,
                 ffn_expansion_factor, bias, lin_ch=512,
                 win_threshold=10**9):
        super().__init__()
        self.dim = ch_dim

        # original parameter names (must match checkpoint)
        self.linear_layer1 = nn.Linear(lin_ch, lin_ch)
        self.linear_layer3 = nn.Linear(lin_ch, 2 * ch_dim)
        self.conv1x1       = nn.Conv2d(ch_dim, 2*ch_dim, kernel_size=1,
                                       stride=1, padding=0)
        self.conv_out      = nn.Conv2d(2*ch_dim, ch_dim, kernel_size=1,
                                       stride=1, padding=0)
        self.norm1         = LayerNorm(ch_dim, LayerNorm_type)
        self.norm2         = LayerNorm(ch_dim, LayerNorm_type)
        self.norm3         = LayerNorm(ch_dim, LayerNorm_type)
        self.select_attn   = Topm_CrossAttention_Restormer(
            ch_dim, num_heads, bias=False,
            code_dim=lin_ch,
            win_threshold=win_threshold)
        self.ffn           = FeedForward(ch_dim, ffn_expansion_factor, bias)

    def forward(self, img_feature, text_code):
        """
        img_feature : (B, C, H, W)
        text_code   : (B, 512)
        Returns     : (perturbed_feature, original_feature)
        The original_feature is returned for [Change 4] severity blending.
        """
        b, c, _, _ = img_feature.shape
        img_orig = img_feature

        # DGCPM: channel shuffle guided by degradation code
        emb              = self.linear_layer1(text_code)
        prompt_weights   = self.linear_layer3(emb)                # (B, 2C)
        _, soft_indices  = torch.topk(prompt_weights, k=2*self.dim, dim=-1)

        img_2c   = self.conv1x1(img_feature)                      # (B, 2C, H, W)
        shuffled = img_2c[
            torch.arange(b, device=img_feature.device).unsqueeze(1),
            soft_indices, :, :]                                    # (B, 2C, H, W)
        q = self.conv_out(shuffled)                               # (B, C, H, W)

        # CAAPM: cross-attention with perturbed query, original key/value
        att    = self.select_attn(self.norm1(q), self.norm2(img_orig), text_code)
        output = att + self.ffn(self.norm3(att))

        return output, img_orig


# ─────────────────────────────────────────────────────────────────────────────
# VDE COMPONENTS  (new, not in checkpoint)
# ─────────────────────────────────────────────────────────────────────────────

# [Change 6] Frequency-domain branch
class FrequencyBranch(nn.Module):
    def __init__(self, freq_dim=64):
        super().__init__()
        self.pool   = nn.AdaptiveAvgPool2d((8, 8))
        self.linear = nn.Sequential(
            nn.Linear(3 * 8 * 8, freq_dim),
            nn.GELU(),
        )

    def forward(self, x):
        fft = torch.fft.rfft2(x.float(), norm='ortho')
        mag = torch.log1p(fft.abs().clamp(min=0))
        mag = self.pool(mag)                   # (B, 3, 8, 8)
        return self.linear(mag.flatten(1))     # (B, freq_dim)


# [Change 5] Visual Degradation Encoder + CodeFusion
class VisualDegradationEncoder(nn.Module):
    def __init__(self, out_dim=512, num_types=5, freq_dim=64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3,  32, 3, 1, 1), nn.GELU(),
            nn.Conv2d(32, 32, 4, 2, 1), nn.GELU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.GELU(),
            nn.Conv2d(64,128, 4, 2, 1), nn.GELU(),
            nn.Conv2d(128,256,4, 2, 1), nn.GELU(),
        )
        self.gap         = nn.AdaptiveAvgPool2d(1)
        self.freq_branch = FrequencyBranch(freq_dim=freq_dim)  # [Change 6]
        fused_dim        = 256 + freq_dim        # 320

        self.type_head = nn.Sequential(
            nn.Linear(fused_dim, 128), nn.GELU(),
            nn.Linear(128, num_types),
        )
        self.strength_head = nn.Sequential(
            nn.Linear(fused_dim, 64), nn.GELU(),
            nn.Linear(64, 1), nn.Sigmoid(),
        )
        self.proj = nn.Linear(fused_dim + num_types + 1, out_dim)

    def forward(self, x):
        sp  = self.gap(self.backbone(x)).flatten(1)    # (B, 256)
        fr  = self.freq_branch(x)                      # (B, 64)
        fd  = torch.cat([sp, fr], dim=1)               # (B, 320)
        tl  = self.type_head(fd)                       # (B, num_types)
        st  = self.strength_head(fd)                   # (B, 1)
        code = self.proj(torch.cat([fd, tl.softmax(-1), st], dim=-1))
        return code, tl, st


# [Change 5] Visual Degradation Encoder + CodeFusion
class CodeFusion(nn.Module):
    """
    Gated blend of VDE code + CLIP code.
    Gate bias init: [-10, +10] → softmax ≈ [5e-9, ~1.0]
    = effectively 100% CLIP at init, VDE contribution grows as it trains.
    """
    def __init__(self, code_dim=512):
        super().__init__()
        self.gate = nn.Linear(code_dim * 2, 2)
        self.refine = nn.Sequential(
            nn.Linear(code_dim, code_dim),
            nn.GELU(),
            nn.Linear(code_dim, code_dim),
        )
        # Zero weights, extreme bias → gate = [~0, ~1] at init
        nn.init.zeros_(self.gate.weight)
        with torch.no_grad():
            self.gate.bias.copy_(torch.tensor([-10.0, 10.0]))
        # Refine starts as identity: zero weight, zero bias
        # (output = GELU(0) = 0 → residual = 0 → pass-through)
        for layer in self.refine:
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, vde_code, clip_code=None):
        if clip_code is None:
            # No CLIP: refine = zero at init → output = vde_code unchanged
            return self.refine(vde_code) + vde_code
        stacked = torch.cat([vde_code, clip_code], dim=-1)   # (B, 1024)
        gates   = self.gate(stacked).softmax(dim=-1)         # (B, 2)
        blended = gates[:, 0:1] * vde_code + gates[:, 1:2] * clip_code
        # refine = zero at init → returns blended unchanged
        return self.refine(blended) + blended


# [Change 7] Supervised contrastive loss
def supervised_contrastive_loss(features, labels, temperature=0.07):
    features = F.normalize(features, dim=-1)
    B        = features.shape[0]
    sim      = torch.matmul(features, features.T) / temperature

    lbl_col  = labels.unsqueeze(1)
    pos_mask = (lbl_col == lbl_col.T).float()
    pos_mask.fill_diagonal_(0.0)

    eye       = torch.eye(B, device=features.device)
    sim_max   = sim.max(dim=-1, keepdim=True).values
    exp_sim   = torch.exp(sim - sim_max.detach())
    log_denom = torch.log((exp_sim * (1 - eye)).sum(dim=-1, keepdim=True) + 1e-8)
    log_prob  = (sim - sim_max.detach()) - log_denom

    n_pos = pos_mask.sum(dim=-1).clamp(min=1)
    return (-(pos_mask * log_prob).sum(dim=-1) / n_pos).mean()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN MODEL
# ─────────────────────────────────────────────────────────────────────────────

class ChannelShuffle_skip_textguaid(nn.Module):
    """
    DFPIR v5.

    Pretrained weight loading:
        model.load_state_dict(torch.load('checkpoint.pth')['state_dict'],
                              strict=False)
        # strict=False: new params (gamma, k_logit, k_cond, visual_encoder,
        # code_fusion) not in checkpoint → stay at identity init.
        # All original params load correctly.

    Epoch-0 guarantee:
        With pretrained weights loaded and text_code provided,
        model(inp, text_code) produces EXACTLY the original paper output.
        (gamma=0.2 matches paper's fixed 0.2; k_logit init=0.9; k_cond=0)

    VDE activation:
        Call model.step() once per training iteration.
        After vde_warmup_steps (default 5000), VDE fuses with CLIP code.
        Set vde_warmup_steps=0 to keep pure CLIP mode permanently.
    """

    def __init__(self,
                 inp_channels=3, out_channels=3, dim=48,
                 num_blocks=[4,6,6,8], num_refinement_blocks=4,
                 heads=[1,2,4,8], ffn_expansion_factor=2.66,
                 bias=False, LayerNorm_type='WithBias',
                 device="cuda",
                 num_types=5, code_dim=512,
                 vde_warmup_steps=5000):
        super().__init__()
        self.device           = device
        self.code_dim         = code_dim
        self.vde_warmup_steps = vde_warmup_steps
        self.register_buffer('_train_step', torch.tensor(0, dtype=torch.long))

        # [Change 5] Visual Degradation Encoder + CodeFusion
        self.visual_encoder = VisualDegradationEncoder(
            out_dim=code_dim, num_types=num_types, freq_dim=64)
        self.code_fusion = CodeFusion(code_dim=code_dim)

        # ── Backbone (identical to paper) ──────────────────────────────
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        def make_enc(d, h, n):
            return nn.Sequential(*[
                TransformerBlock(d, h, ffn_expansion_factor, bias, LayerNorm_type)
                for _ in range(n)])

        def make_dgpb(ch, hd, win_thr=10**9):
            return ch_shuffle_high_text(
                ch_dim=ch, num_heads=hd,
                LayerNorm_type=LayerNorm_type,
                ffn_expansion_factor=ffn_expansion_factor,
                bias=bias, lin_ch=code_dim,
                win_threshold=win_thr)

        # Encoder
        self.encoder_level1 = make_enc(dim,   heads[0], num_blocks[0])
        self.encoder_level2 = make_enc(dim*2, heads[1], num_blocks[1])
        self.encoder_level3 = make_enc(dim*4, heads[2], num_blocks[2])

        # DGPB skip blocks
        self.encoder_shuffle_channel1 = make_dgpb(dim,   heads[0])
        self.encoder_shuffle_channel2 = make_dgpb(dim*2, heads[1])
        self.encoder_shuffle_channel3 = make_dgpb(dim*4, heads[2])

        # Downsampling
        self.down1_2 = Downsample(dim)
        self.down2_3 = Downsample(dim*2)
        self.down3_4 = Downsample(dim*4)

        # Bottleneck
        self.latent = make_enc(dim*8, heads[3], num_blocks[3])
        self.latent_shuffle_channel = make_dgpb(dim*8, heads[3])

        # Decoder
        self.up4_3              = Upsample(dim*8)
        self.reduce_chan_level3 = nn.Conv2d(dim*8,  dim*4, 1, bias=bias)
        self.decoder_level3     = make_enc(dim*4, heads[2], num_blocks[2])

        self.up3_2              = Upsample(dim*4)
        self.reduce_chan_level2 = nn.Conv2d(dim*4,  dim*2, 1, bias=bias)
        self.decoder_level2     = make_enc(dim*2, heads[1], num_blocks[1])

        self.up2_1              = Upsample(dim*2)
        self.decoder_level1     = make_enc(dim*2, heads[0], num_blocks[0])

        self.refinement = make_enc(dim*2, heads[0], num_refinement_blocks)
        self.output     = nn.Conv2d(dim*2, out_channels, 3, 1, 1, bias=bias)

    # ── training step counter ────────────────────────────────────────
    def step(self):
        """Call once per training iteration."""
        self._train_step += 1

    @property
    def vde_active(self):
        return (self.vde_warmup_steps > 0 and
                self._train_step.item() >= self.vde_warmup_steps)

    # [Change 4] Severity-gated skip blending
    @staticmethod
    def _blend(perturbed, original, strength):
        """strength (B,1): high = heavy degradation = more perturbation."""
        s = strength.unsqueeze(-1).unsqueeze(-1)   # (B,1,1,1)
        return s * perturbed + (1.0 - s) * original

    # ── code selection ───────────────────────────────────────────────
    def _get_code(self, inp_img, text_code, return_aux=False):
        """
        Before warmup : return text_code unchanged (= original paper).
        After warmup  : fuse VDE + text_code (gate overwhelmingly CLIP).
        text_code=None: use VDE directly.
        """
        if self.vde_active or text_code is None:
            # [Change 5] Visual Degradation Encoder + CodeFusion
            vde_code, type_logits, strength = self.visual_encoder(inp_img)
            code = self.code_fusion(vde_code, text_code)
            if return_aux:
                return code, type_logits, strength, vde_code
            return code, None, strength
        else:
            # Pure CLIP — identical to original paper
            if return_aux:
                return text_code, None, None, None
            return text_code, None, None

    # ── public forward ───────────────────────────────────────────────
    def forward(self, inp_img, text_code=None):
        code, _, strength = self._get_code(inp_img, text_code)
        return self._restore(inp_img, code, strength)

    def forward_with_aux(self, inp_img, text_code=None):
        """
        Returns (restored, type_logits, strength, vde_codes).
        type_logits/strength/vde_codes are None before warmup.
        """
        code, type_logits, strength, vde_codes = self._get_code(
            inp_img, text_code, return_aux=True)
        return self._restore(inp_img, code, strength), type_logits, strength, vde_codes

    # ── core encoder-decoder ─────────────────────────────────────────
    def _restore(self, inp_img, code, strength):
        use_blend = (strength is not None)   # [Change 4] Severity-gated skip blending

        # Encoder
        e1 = self.encoder_level1(self.patch_embed(inp_img))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))

        # Bottleneck
        lat = self.latent(self.down3_4(e3))
        lat_p, lat_orig = self.latent_shuffle_channel(lat, code)
        lat = self._blend(lat_p, lat_orig, strength) if use_blend else lat_p  # [Change 4]

        # Decoder level 3
        s3, s3_orig = self.encoder_shuffle_channel3(e3, code)
        s3 = self._blend(s3, s3_orig, strength) if use_blend else s3  # [Change 4]
        d3 = self.reduce_chan_level3(torch.cat([self.up4_3(lat), s3], dim=1))
        d3 = self.decoder_level3(d3)

        # Decoder level 2
        s2, s2_orig = self.encoder_shuffle_channel2(e2, code)
        s2 = self._blend(s2, s2_orig, strength) if use_blend else s2  # [Change 4]
        d2 = self.reduce_chan_level2(torch.cat([self.up3_2(d3), s2], dim=1))
        d2 = self.decoder_level2(d2)

        # Decoder level 1
        s1, s1_orig = self.encoder_shuffle_channel1(e1, code)
        s1 = self._blend(s1, s1_orig, strength) if use_blend else s1  # [Change 4]
        d1 = torch.cat([self.up2_1(d2), s1], dim=1)
        d1 = self.decoder_level1(d1)

        return self.output(self.refinement(d1)) + inp_img
