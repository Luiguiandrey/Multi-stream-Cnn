# msmap_fcn2.py - exact fully-convolutional form of the chm_s2 model.
#
# Two streams with DIFFERENT lattices:
#   CHM : total stride 32 @ 0.2 m -> one feature cell per 6.4 m
#         pool 16 cells = 512 px = 102.4 m footprint (500 px patch centred, off=6)
#   S2  : total stride  2 @  10 m -> one feature cell per 20 m
#         pool  8 cells =  16 px = 160 m footprint (off=0)
#
# Pooling is kept EXPLICIT (AvgPool2d) because the patch model computes
# head(GAP(features)); applying the head per cell is a different, non-linear
# operator.  With a patch-sized input both pools collapse to 1x1 and this
# reproduces the patch model exactly - which msmap_validate2.py asserts.

import os, importlib.util
import torch, torch.nn as nn, torch.nn.functional as F

SRC = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, SRC)
from msmap_model import (load_ablation_module, linear_to_conv1x1,
                         ChannelLayerNorm, mlp_to_conv)

CHM_STRIDE, CHM_POOL, CHM_PATCH = 32, 16, 500
SEN_STRIDE, SEN_POOL, SEN_PATCH = 2, 8, 16
CHM_OFF = (CHM_POOL * CHM_STRIDE - CHM_PATCH) // 2      # 6 px
SEN_OFF = (SEN_POOL * SEN_STRIDE - SEN_PATCH) // 2      # 0 px

CFG_CHM_S2 = {'chm': 1, 'dtm': 0, 'rgb': 0, 'ir': 0,
              'sen': 1, 'aux': 1, 'chmstats': 1}


def build_chm_s2(ab2, nt=None, na=None):
    nt = nt if nt is not None else len(ab2.TARGETS)
    na = na if na is not None else 6 + len(ab2.FTYPE) + len(ab2.ALTI)
    return ab2.Model(nt, na, cfg=CFG_CHM_S2)


def _drop_gap(stream):
    ch = list(stream.children())
    assert isinstance(ch[-1], nn.Flatten), type(ch[-1])
    assert isinstance(ch[-2], nn.AdaptiveAvgPool2d), type(ch[-2])
    return nn.Sequential(*ch[:-2])


class MSMapFCN2(nn.Module):
    # chm_stride / sen_stride are in FEATURE cells:
    #   CHM ground spacing = chm_stride * 6.4 m
    #   S2  ground spacing = sen_stride * 20  m
    def __init__(self, base, chm_stride=1, sen_stride=1):
        super().__init__()
        self.chm_bb = _drop_gap(base.chm)
        self.sen_bb = _drop_gap(base.sen)
        assert base.aux is not None, 'chm_s2 carries the auxiliary MLP'
        self.aux_mlp   = base.aux
        self.aux_dense = mlp_to_conv(base.aux)
        self.head      = mlp_to_conv(base.fus)

        self.chm_pool = nn.AvgPool2d(CHM_POOL, stride=chm_stride)
        self.sen_pool = nn.AvgPool2d(SEN_POOL, stride=sen_stride)
        self.chm_stride, self.sen_stride = chm_stride, sen_stride

        lins = [m for m in base.fus.children() if isinstance(m, nn.Linear)]
        self.fin, self.nt = lins[0].in_features, lins[-1].out_features
        self.c_chm, self.c_sen, self.c_aux = 512, 256, 128
        assert self.fin == self.c_chm + self.c_sen + self.c_aux, \
            'fusion width %d != 512+256+128' % self.fin

    # ---- embeddings (each already pooled to its footprint) --------------
    def embed_chm(self, chm):
        return self.chm_pool(self.chm_bb(chm))        # (B,512,H,W) @ 6.4 m
    def embed_sen(self, sen):
        return self.sen_pool(self.sen_bb(sen))        # (B,256,H,W) @ 20 m

    def embed_aux(self, aux_vec=None, aux_map=None, like=None):
        if aux_map is not None:
            return self.aux_dense(aux_map)
        if aux_vec is None:
            raise ValueError('supply aux_vec or aux_map - zeroing aux is invalid')
        a = self.aux_mlp(aux_vec)[:, :, None, None]
        if like is not None:
            a = a.expand(like.shape[0], self.c_aux, like.shape[2], like.shape[3])
        return a

    def fuse(self, pc, ps, pa):
        # all three must already be on the SAME output grid
        assert pc.shape[-2:] == ps.shape[-2:] == pa.shape[-2:], \
            (pc.shape, ps.shape, pa.shape)
        return self.head(torch.cat([pc, ps, pa], dim=1))

    def forward(self, chm, sen, aux_vec=None, aux_map=None):
        pc = self.embed_chm(chm)
        ps = self.embed_sen(sen)
        assert pc.shape[-2:] == ps.shape[-2:], (
            'lattices differ (%s vs %s): for a mosaic use embed_* + resample_to '
            'and fuse(), not forward()' % (tuple(pc.shape[-2:]), tuple(ps.shape[-2:])))
        pa = self.embed_aux(aux_vec, aux_map, like=pc)
        return self.fuse(pc, ps, pa)

    # ---- georeferenced resampling of an embedding onto an output grid ---
    @staticmethod
    def resample_to(emb, src_x0, src_y0, src_step, out_x, out_y, mode='bilinear'):
        # emb      : (B,C,H,W) embedding whose cell (i,j) centre is at
        #            world  x = src_x0 + j*src_step ,  y = src_y0 - i*src_step
        # out_x/y  : 1-D tensors of output cell-centre world coords
        B, C, H, W = emb.shape
        gx = (out_x[None, :] - src_x0) / src_step          # (1,Wo) in src cols
        gy = (src_y0 - out_y[:, None]) / src_step          # (Ho,1) in src rows
        nx = (2 * gx / max(W - 1, 1) - 1).expand(len(out_y), len(out_x))
        ny = (2 * gy / max(H - 1, 1) - 1).expand(len(out_y), len(out_x))
        grid = torch.stack([nx, ny], -1)[None].to(emb.device, emb.dtype)
        grid = grid.expand(B, -1, -1, -1)
        return F.grid_sample(emb, grid, mode=mode,
                             padding_mode='border', align_corners=True)
