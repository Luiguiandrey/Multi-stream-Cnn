# msmap_model.py — exact fully-convolutional conversion of the MS-FEED
# `chm_only` configuration (CHM ResNet stream 512-d + auxiliary MLP 128-d -> 640).
#
# The patch model computes  head( GAP(features) ).  Replacing Linear with 1x1
# Conv2d alone gives  head(features_percell), a DIFFERENT operator because the
# head is non-linear.  The exact dense equivalent keeps the average explicitly:
# AvgPool2d(16, stride=s) over a stride-32 feature map reproduces the GAP of the
# corresponding 500 px window, so each output cell is the model's own plot-level
# prediction evaluated on a 100 x 100 m footprint.

import os, importlib.util
import torch, torch.nn as nn

SRC = os.path.dirname(os.path.abspath(__file__))
FEAT_STRIDE = 32          # CHM stream total downsampling
POOL        = 16          # 500 px patch -> 16 x 16 feature window


def load_ablation_module(path=None):
    # Import ablation_v2.py as a module and pin CFG to chm_only.
    path = path or os.path.join(SRC, 'ablation_v2.py')
    spec = importlib.util.spec_from_file_location("ab2", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.CFG = m.CONFIGS['chm_only']
    return m


def build_chm_only(ab2, nt=None, na=None):
    nt = nt if nt is not None else len(ab2.TARGETS)
    na = na if na is not None else 6 + len(ab2.FTYPE) + len(ab2.ALTI)
    return ab2.Model(nt, na, cfg=ab2.CONFIGS['chm_only'])


def linear_to_conv1x1(lin):
    c = nn.Conv2d(lin.in_features, lin.out_features, 1)
    with torch.no_grad():
        c.weight.copy_(lin.weight.view(lin.out_features, lin.in_features, 1, 1))
        c.bias.copy_(lin.bias)
    return c


class ChannelLayerNorm(nn.Module):
    # Trained LayerNorm applied over the channel dim of (B,C,H,W).
    def __init__(self, ln):
        super().__init__()
        self.ln = ln
    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def mlp_to_conv(seq):
    # Convert an nn.Sequential of Linear/LayerNorm/ReLU/Dropout to 1x1 convs.
    out = []
    for m in seq.children():
        if isinstance(m, nn.Linear):
            out.append(linear_to_conv1x1(m))
        elif isinstance(m, nn.LayerNorm):
            out.append(ChannelLayerNorm(m))
        else:
            out.append(m)
    return nn.Sequential(*out)


class MSMapFCN(nn.Module):
    # Dense predictor. stride is in FEATURE cells:
    #   ground spacing = stride * 32 * px_size
    # With 0.2 m pixels, stride=1 -> 6.4 m spacing, each cell covering 100x100 m.
    #
    #   forward(chm, aux_vec=...)  aux constant over the scene (plot validation)
    #   forward(chm, aux_map=...)  aux varying per output cell (real mapping)

    def __init__(self, base, stride=1, pool=POOL):
        super().__init__()
        ch = list(base.chm.children())
        assert isinstance(ch[-1], nn.Flatten), "expected Flatten last, got %s" % type(ch[-1])
        assert isinstance(ch[-2], nn.AdaptiveAvgPool2d), "expected GAP, got %s" % type(ch[-2])
        self.backbone = nn.Sequential(*ch[:-2])
        self.pool     = nn.AvgPool2d(pool, stride=stride)
        self.pool_k, self.stride = pool, stride

        assert base.aux is not None, "chm_only must carry the auxiliary MLP"
        self.aux_dense = mlp_to_conv(base.aux)   # for aux_map
        self.aux_mlp   = base.aux                # for aux_vec
        self.head      = mlp_to_conv(base.fus)

        lins = [m for m in base.fus.children() if isinstance(m, nn.Linear)]
        self.fin   = lins[0].in_features
        self.nt    = lins[-1].out_features
        self.c_chm = 512
        self.c_aux = self.fin - self.c_chm
        assert self.c_aux == 128, "unexpected aux width %d (fin=%d)" % (self.c_aux, self.fin)

    def features(self, chm):
        return self.backbone(chm)                              # (B,512,H,W)

    def forward(self, chm, aux_vec=None, aux_map=None):
        p = self.pool(self.features(chm))                      # (B,512,Ho,Wo)
        B, _, Ho, Wo = p.shape
        if aux_map is not None:
            a = self.aux_dense(aux_map)                        # (B,128,Ho,Wo)
            assert a.shape[-2:] == (Ho, Wo), (a.shape, (Ho, Wo))
        elif aux_vec is not None:
            a = self.aux_mlp(aux_vec)[:, :, None, None].expand(B, self.c_aux, Ho, Wo)
        else:
            raise ValueError("supply aux_vec or aux_map - zeroing aux is invalid")
        return self.head(torch.cat([p, a], dim=1))             # (B,nt,Ho,Wo)

    def out_geometry(self, in_px, px_size=0.2):
        # Output grid for an input tile of in_px pixels.
        hf = in_px // FEAT_STRIDE
        ho = (hf - self.pool_k) // self.stride + 1
        return dict(feat=hf, out=ho,
                    cell_m=self.stride * FEAT_STRIDE * px_size,
                    footprint_m=self.pool_k * FEAT_STRIDE * px_size,
                    margin_px=(self.pool_k * FEAT_STRIDE) // 2)
