import torch
from torch import nn
from einops import rearrange
import numbers
import pywt
from torch.autograd import Function
import torch.nn.functional as F
from basicsr.utils.registry import ARCH_REGISTRY
from natten.functional import na2d_av, na2d_qk


###### split image to windows ######
def img2windows(img, H_sp, W_sp):
    """
    img: B C H W
    """
    B, C, H, W = img.shape
    img_reshape = img.view(B, C, H // H_sp, H_sp, W // W_sp, W_sp)
    img_perm = img_reshape.permute(0, 2, 4, 3, 5, 1).contiguous().reshape(-1, H_sp * W_sp, C)
    return img_perm


###### reverse windows to image ######
def windows2img(img_splits_hw, H_sp, W_sp, H, W):
    """
    img_splits_hw: B' H W C
    """
    B = int(img_splits_hw.shape[0] / (H * W / H_sp / W_sp))

    img = img_splits_hw.view(B, H // H_sp, W // W_sp, H_sp, W_sp, -1)
    img = img.permute(0, 5, 1, 3, 2, 4).contiguous().view(B, -1, H, W)
    return img


def Pixelshuffle_Block(in_channels, out_channels, upscale_factor=2, kernel_size=3, stride=1):
    conv = nn.Conv2d(in_channels, out_channels * (upscale_factor ** 2), (kernel_size, kernel_size), (stride, stride),
                     padding='same')
    pixel_shuffle = nn.PixelShuffle(upscale_factor)
    return nn.Sequential(conv, pixel_shuffle)


# Layer Norm
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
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
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class MSConv(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.dim = in_dim // 4
        self.conv1 = nn.Conv2d(in_dim, in_dim, (1, 1))
        self.dwc = InceptionDWG(in_dim)
        self.conv1x1_2 = nn.Conv2d(in_dim, in_dim, (1, 1))
        self.act = nn.GELU()

    def forward(self, input):
        out = self.conv1(input)
        out = self.dwc(out)
        out = self.conv1x1_2(self.act(out))
        return out


######  Inception Depth-Wise Convolution Group  ######
class InceptionDWG(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.dim = in_dim // 4
        self.conv2_1 = nn.Conv2d(in_dim // 4, in_dim // 4, 3, padding=1,groups=in_dim // 4)
        self.conv2_2 = nn.Conv2d(in_dim // 4, in_dim // 4, (5,3), padding=(2,1),groups=in_dim // 4)
        self.conv2_3 = nn.Conv2d(in_dim // 4, in_dim // 4, (3,5), padding=(1,2),groups=in_dim // 4)
        self.conv2_4 = nn.Sequential(
            nn.Conv2d(in_dim // 4, in_dim // 4, 3, padding=1, groups=in_dim // 4),
            nn.Conv2d(in_dim // 4, in_dim // 4, 3, padding=1, groups=in_dim // 4)
        )

    def forward(self, input):
        x = torch.split(input, self.dim, 1)
        x1 = self.conv2_1(x[0])
        x2 = self.conv2_2(x[1])
        x3 = self.conv2_3(x[2])
        x4 = self.conv2_4(x[3])
        out = torch.cat([x1,x2,x3,x4], dim=1)
        return out


class R_MSConv(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.conv1 = MSConv(in_dim)

    def forward(self, input):
        out = self.conv1(input) + input
        return out

class GDFN(nn.Module):
    def __init__(self, dim, mlp_ratio=2.):
        super().__init__()
        self.dim = dim
        hidden_dim = int(dim * mlp_ratio)
        self.fc1 = nn.Conv2d(dim, hidden_dim, 1)
        self.dwconv = nn.Conv2d(hidden_dim,hidden_dim,kernel_size=3,padding=1,groups=hidden_dim)
        self.fc2 = nn.Conv2d(hidden_dim // 2, dim, 1)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.dwconv(x) +x
        x1, x2 = x.chunk(2, dim=1)
        x = self.act(x1) * x2
        x = self.fc2(x)
        return x

class DWT_Function(Function):
    @staticmethod
    def forward(ctx, x, w_ll, w_lh, w_hl, w_hh):
        x = x.contiguous()
        ctx.save_for_backward(w_ll, w_lh, w_hl, w_hh)
        ctx.shape = x.shape

        dim = x.shape[1]
        x_ll = torch.nn.functional.conv2d(x, w_ll.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_lh = torch.nn.functional.conv2d(x, w_lh.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_hl = torch.nn.functional.conv2d(x, w_hl.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x_hh = torch.nn.functional.conv2d(x, w_hh.expand(dim, -1, -1, -1), stride=2, groups=dim)
        x = torch.cat([x_ll, x_lh, x_hl, x_hh], dim=1)
        return x

    @staticmethod
    def backward(ctx, dx):
        if ctx.needs_input_grad[0]:
            w_ll, w_lh, w_hl, w_hh = ctx.saved_tensors
            B, C, H, W = ctx.shape
            dx = dx.view(B, 4, -1, H // 2, W // 2)

            dx = dx.transpose(1, 2).reshape(B, -1, H // 2, W // 2)
            filters = torch.cat([w_ll, w_lh, w_hl, w_hh], dim=0).repeat(C, 1, 1, 1)
            dx = torch.nn.functional.conv_transpose2d(dx, filters, stride=2, groups=C)

        return dx, None, None, None, None


class IDWT_Function(Function):
    @staticmethod
    def forward(ctx, x, filters):
        ctx.save_for_backward(filters)
        ctx.shape = x.shape

        B, _, H, W = x.shape
        x = x.view(B, 4, -1, H, W).transpose(1, 2)
        C = x.shape[1]
        x = x.reshape(B, -1, H, W)
        filters = filters.repeat(C, 1, 1, 1)
        x = torch.nn.functional.conv_transpose2d(x, filters, stride=2, groups=C)
        return x

    @staticmethod
    def backward(ctx, dx):
        if ctx.needs_input_grad[0]:
            filters = ctx.saved_tensors
            filters = filters[0]
            B, C, H, W = ctx.shape
            C = C // 4
            dx = dx.contiguous()

            w_ll, w_lh, w_hl, w_hh = torch.unbind(filters, dim=0)
            x_ll = torch.nn.functional.conv2d(dx, w_ll.unsqueeze(1).expand(C, -1, -1, -1), stride=2, groups=C)
            x_lh = torch.nn.functional.conv2d(dx, w_lh.unsqueeze(1).expand(C, -1, -1, -1), stride=2, groups=C)
            x_hl = torch.nn.functional.conv2d(dx, w_hl.unsqueeze(1).expand(C, -1, -1, -1), stride=2, groups=C)
            x_hh = torch.nn.functional.conv2d(dx, w_hh.unsqueeze(1).expand(C, -1, -1, -1), stride=2, groups=C)
            dx = torch.cat([x_ll, x_lh, x_hl, x_hh], dim=1)
        return dx, None


class IDWT_2D(nn.Module):
    def __init__(self, wave):
        super(IDWT_2D, self).__init__()
        w = pywt.Wavelet(wave)
        rec_hi = torch.Tensor(w.rec_hi)
        rec_lo = torch.Tensor(w.rec_lo)

        w_ll = rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1)
        w_lh = rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1)
        w_hl = rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1)
        w_hh = rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1)

        w_ll = w_ll.unsqueeze(0).unsqueeze(1)
        w_lh = w_lh.unsqueeze(0).unsqueeze(1)
        w_hl = w_hl.unsqueeze(0).unsqueeze(1)
        w_hh = w_hh.unsqueeze(0).unsqueeze(1)
        filters = torch.cat([w_ll, w_lh, w_hl, w_hh], dim=0)
        self.register_buffer('filters', filters)
        self.filters = self.filters.to(dtype=torch.float32)

    def forward(self, x):
        return IDWT_Function.apply(x, self.filters)

class DWT_2D(nn.Module):
    def __init__(self, wave):
        super(DWT_2D, self).__init__()
        w = pywt.Wavelet(wave)
        dec_hi = torch.Tensor(w.dec_hi[::-1])
        dec_lo = torch.Tensor(w.dec_lo[::-1])

        w_ll = dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1)
        w_lh = dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1)
        w_hl = dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1)
        w_hh = dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1)

        self.register_buffer('w_ll', w_ll.unsqueeze(0).unsqueeze(0))
        self.register_buffer('w_lh', w_lh.unsqueeze(0).unsqueeze(0))
        self.register_buffer('w_hl', w_hl.unsqueeze(0).unsqueeze(0))
        self.register_buffer('w_hh', w_hh.unsqueeze(0).unsqueeze(0))

        self.w_ll = self.w_ll.to(dtype=torch.float32)
        self.w_lh = self.w_lh.to(dtype=torch.float32)
        self.w_hl = self.w_hl.to(dtype=torch.float32)
        self.w_hh = self.w_hh.to(dtype=torch.float32)

    def forward(self, x):
        return DWT_Function.apply(x, self.w_ll, self.w_lh, self.w_hl, self.w_hh)

class SASR(nn.Module):
    def __init__(self, dim,dw_sizes=(1, 3, 5, 7)):
        super(SASR, self).__init__()
        self.proj_in = nn.Conv2d(dim, dim, 1)
        self.length = len(dw_sizes)

        self.dwconvs = nn.ModuleList()
        for i in range(len(dw_sizes)):
            conv = nn.Conv2d(dim, dim, kernel_size=dw_sizes[i], padding=dw_sizes[i] // 2, groups=dim)
            self.dwconvs.append(conv)

        self.gelu = nn.GELU()
        self.proj_out = nn.Conv2d(dim, dim, 1)

    def forward(self, input):
        x = self.proj_in(input)

        dw_out = []
        for i in range(self.length):
            dw_out.append(self.dwconvs[i](x))
        x = sum(dw_out) / self.length + x

        x = self.proj_out(self.gelu(x))
        return x

class WSA_SCR(nn.Module):
    def __init__(self, dim, window_size=[16, 8], num_heads=6):
        super(WSA_SCR, self).__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.down = nn.Conv2d(dim, dim // 4, kernel_size=1)
        self.q = nn.Conv2d(dim, dim, kernel_size=1)
        self.kv = nn.Conv2d(dim, 2 * dim, kernel_size=1)
        self.fusion = nn.Conv2d(dim, dim, kernel_size=1)

        self.dwt = DWT_2D('haar')
        self.idwt = IDWT_2D(wave='haar')

        self.mona = SASR(dim//4)
        self.proj_out = nn.Conv2d(int(1.25*dim), dim, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)

    def im2cswin(self, x, H_sp, W_sp):
        B, C, H, W = x.shape
        x = img2windows(x, H_sp, W_sp)
        x = x.reshape(-1, H_sp * W_sp, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()
        return x

    def forward(self, x):
        B, C, H, W = x.shape

        q = self.q(x)

        x_reduce = self.down(x)
        x_dwt = self.dwt(x_reduce)
        x_fusion = self.fusion(x_dwt)

        kv = self.kv(x_fusion)
        k, v = torch.chunk(kv, 2, dim=1)

        ###Cross Self-Attention###
        q_window = self.im2cswin(q, self.window_size[0], self.window_size[0])
        k_window = self.im2cswin(k, self.window_size[1], self.window_size[1])
        v_window = self.im2cswin(v, self.window_size[1], self.window_size[1])

        q_window = q_window * self.scale

        attn = (q_window @ k_window.transpose(-2, -1))
        attn = self.softmax(attn)

        attn_out = attn @ v_window

        attn_out = attn_out.transpose(1, 2).reshape(-1, self.window_size[0] * self.window_size[0], C)
        attn_out = windows2img(attn_out, self.window_size[0], self.window_size[0], H, W)

        ###Mona###
        x_idwt= self.idwt(x_fusion)
        mona_out = self.mona(x_idwt)

        out = self.proj_out(torch.cat([attn_out, mona_out], dim=1))

        return out

class WST(nn.Module):
    def __init__(self, in_channels, window_size=[16, 8], shift_size=0, mlp_ratio=2.):
        super().__init__()

        self.in_channels = in_channels
        self.shift_size = shift_size
        self.window_size = window_size

        self.wsa = WSA_SCR(in_channels, window_size)

        self.ffn = GDFN(in_channels, mlp_ratio=mlp_ratio)

        self.norm1 = LayerNorm(in_channels, LayerNorm_type='WithBias')
        self.norm2 = LayerNorm(in_channels, LayerNorm_type='WithBias')

    def forward(self, x):
        B, C, H, W = x.shape

        pad_l = pad_t = 0
        pad_r = (self.window_size[0] - W % self.window_size[0]) % self.window_size[0]
        pad_b = (self.window_size[0] - H % self.window_size[0]) % self.window_size[0]
        x = F.pad(x, (pad_l, pad_r, pad_t, pad_b))
        shortcut = x

        if self.shift_size > 0:
            shift_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(-2, -1))

        else:
            shift_x = x

        shift_x_norm = self.norm1(shift_x)
        attened_x = self.wsa(shift_x_norm)

        # shift reverse
        if self.shift_size > 0:
            x = torch.roll(attened_x, shifts=(self.shift_size, self.shift_size), dims=(-2, -1))
        else:
            x = attened_x

        if pad_r or pad_b > 0:
            x = x[:, :, :H, :W].contiguous()
            shortcut = shortcut[:, :, :H, :W].contiguous()
        x = shortcut + x
        x = x + self.ffn(self.norm2(x))
        return x

class MDA_EA(nn.Module):
    def __init__(
            self,
            dim,
            num_head=6,
            kernel_sizes=[7, 9, 11],
            dilations=[9, 7, 5],
            qkv_bias=True,
            qk_scale=None,
            attn_drop=0.0,
            proj_drop=0.0,
    ):
        super().__init__()
        assert len(kernel_sizes) == len(dilations)

        self.k = len(kernel_sizes)
        self.channels = []
        for i in range(self.k):
            if i == 0:
                channels = dim * 3 - dim * 3 // len(kernel_sizes) * (len(kernel_sizes) - 1)
            else:
                channels = dim * 3 // len(kernel_sizes)
            assert (channels % (3 * num_head // self.k) == 0)
            self.channels.append(channels)

        self.num_head = num_head
        self.head_dim = dim // self.num_head
        self.scale = qk_scale or self.head_dim ** -0.5
        self.kernel_sizes = kernel_sizes
        self.dilations = dilations
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop_rate = attn_drop
        self.attn_drop = nn.Dropout(self.attn_drop_rate)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.alpha = nn.Parameter(torch.ones(1), requires_grad=True)

        self.gate = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.Conv2d(dim, dim, kernel_size=3,padding=1,groups=dim),
            nn.GELU()
        )

        self.down_up = nn.Sequential(
            nn.Conv2d(dim, dim // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim // 2, dim, kernel_size=1),
        )

    def forward(self, x):

        short_cut = x
        _, _, ori_H, ori_W = short_cut.shape

        B, C, H, W = x.shape
        target_size = 63
        pad_h = max(target_size - H, 0)
        pad_w = max(target_size - W, 0)

        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        x = x.permute(0, 2, 3, 1).contiguous()

        x = self.qkv(x)
        x = torch.split(x, split_size_or_sections=self.channels, dim=3)
        attns = []
        qk_cache = []
        for i, x_i in enumerate(x):
            B, H, W, C = x_i.shape
            qkv = (x_i.reshape(B, H, W, 3, self.num_head // self.k, self.head_dim).permute(3, 0, 4, 1, 2, 5))
            q, k, v = qkv[0], qkv[1], qkv[2]
            q = q * self.scale

            q_cache = rearrange(q, 'b n h w c -> b (n c) h w ')
            k_cache = rearrange(k, 'b n h w c -> b (n c) h w ')
            qk_cache.append((q_cache + k_cache))

            attn = na2d_qk(
                q,
                k,
                kernel_size=self.kernel_sizes[i],
                dilation=self.dilations[i],
            )
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            y = na2d_av(
                attn,
                v,
                kernel_size=self.kernel_sizes[i],
                dilation=self.dilations[i],
            )
            y = y.permute(0, 2, 3, 1, 4).reshape(B, H, W, C // 3)
            attns.append(y)
        x = torch.cat(attns, dim=3)
        x = self.proj(x).permute(0, 3, 1, 2).contiguous()

        qk_cat = torch.cat(qk_cache, dim=1)
        x = self.alpha * x + (1 - self.alpha) * self.gate(qk_cat)
        x = self.down_up(x)

        return self.proj_drop(x)[:, :, :ori_H, :ori_W]



class NT(nn.Module):
    def __init__(self, in_channels, mlp_ratio=2.):
        super().__init__()

        self.na = MDA_EA(in_channels)
        self.ffn = GDFN(in_channels, mlp_ratio=mlp_ratio)

        self.norm1 = LayerNorm(in_channels, LayerNorm_type='WithBias')
        self.norm2 = LayerNorm(in_channels, LayerNorm_type='WithBias')

    def forward(self, x):
        x = x + self.na(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class Spatial_Attn(nn.Module):
    def __init__(self, c_dim, depth):
        super().__init__()

        swin_body = []

        for i in range(depth):
            if i % 2:
                layer = WST(c_dim)
            else:
                layer = NT(c_dim)
            swin_body.append(layer)
        self.swin_body = nn.Sequential(*swin_body)

    def forward(self, x):
        src = x
        _, _, H, W, = x.shape
        for body in self.swin_body:
            src = body(src)
        info_mix = src

        return info_mix

######  Efficient Transformer Block  ######
class ETB(nn.Module):
    def __init__(self, c_dim, depth):
        super().__init__()
        modules_body = []
        modules_body.append(R_MSConv(c_dim))
        modules_body.extend([Spatial_Attn(c_dim, depth)])
        self.body = nn.Sequential(*modules_body)

    def forward(self, x):
        res = self.body(x)
        res += x
        return res


######  Residual Efficient Transformer Group  ######
class RETG(nn.Module):
    def __init__(self, c_dim, RS_depth, depth):
        super(RETG, self).__init__()

        self.body_1 = nn.ModuleList()
        for _ in range(RS_depth):
            self.body_1.append(ETB(c_dim, depth))
        self.body_1.append(MSConv(c_dim))

        self.distill_0 = nn.Conv2d(c_dim, c_dim // 2, 1)
        self.distill_1 = nn.Conv2d(c_dim, c_dim // 2, 1)
        self.fusion = nn.Conv2d(2 * c_dim , c_dim, 1)

    def forward(self, x):
        short_cut = x
        d0 = self.distill_0(x)
        x = self.body_1[0](x)
        d1 = self.distill_1(x)
        x = self.body_1[1](x)
        x = self.body_1[2](x)
        out_B = self.fusion(torch.cat([d0,d1, x], dim=1))
        out_lr = out_B + short_cut
        return out_lr


@ARCH_REGISTRY.register()
class FSRNet(nn.Module):
    def __init__(self, rgb_mean=[0.4488, 0.4371, 0.4040], upscale_factor=4, c_dim=60, Bsc_depth=4, RS_depth=2,
                 depth=2):
        super(FSRNet, self).__init__()
        self.body = []
        self.mean = torch.Tensor(rgb_mean).view(1, 3, 1, 1)
        self.conv_shallow = nn.Conv2d(3, c_dim, kernel_size=(3, 3), stride=(1, 1), padding='same')
        self.body.extend([RETG(c_dim, RS_depth, depth) for _ in range(Bsc_depth)])
        self.conv_before_upsample = nn.Sequential(MSConv(c_dim))
        self.upsample = nn.Sequential(Pixelshuffle_Block(c_dim, 3, upscale_factor=upscale_factor, kernel_size=3))
        self.bsc_layer = nn.Sequential(*self.body)
        self.c = nn.Conv2d(Bsc_depth * c_dim, c_dim, 1)

    def forward(self, x):
        self.mean = self.mean.type_as(x)
        x = x - self.mean
        out_fea = self.conv_shallow(x)
        x1 = self.bsc_layer[0](out_fea)
        x2 = self.bsc_layer[1](x1)
        x3 = self.bsc_layer[2](x2)
        x4 = self.bsc_layer[3](x3)
        out_B = self.c(torch.cat([x1, x2, x3, x4], dim=1))

        out_lr = self.conv_before_upsample(out_B) + out_fea

        output = self.upsample(out_lr) + self.mean

        return output







