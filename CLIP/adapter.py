import os
import argparse
import random
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image



# Residual CLIP Adapter
class ClipAdapter(nn.Module):
    def __init__(self, c_in, bottleneck=768):
        super(ClipAdapter, self).__init__()
        self.fc1 = nn.Sequential(
            nn.Linear(c_in, bottleneck, bias=False),
            nn.LeakyReLU(inplace=False)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(bottleneck, c_in, bias=False),
            nn.LeakyReLU(inplace=False)
        )

    def forward(self, x):
        x = self.fc1(x)
        y = self.fc2(x)
        return x, y

        
class CLIP_Inplanted(nn.Module):
    def __init__(self,args, clip_model, features): # features=features_list
        super().__init__()
        self.clipmodel = clip_model
        self.image_encoder = clip_model.visual
        self.features = features
        self.device = args.device
        self.seg_adapters = nn.ModuleList( [ClipAdapter(1024, bottleneck=768) for i in range(len(features))] )
        self.det_adapters = nn.ModuleList( [ClipAdapter(1024, bottleneck=768) for i in range(len(features))] )


    def forward(self, x):
        x = self.image_encoder.conv1(x) # [16,1024,17,17]
        x = x.reshape(x.shape[0], x.shape[1], -1) # [16,1024,289]
        x = x.permute(0, 2, 1)  # [16,289,1024]

        x = torch.cat(
            [self.image_encoder.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device),
             x], dim=1)  # [16,290,1024], 第一个元素是全局class token
        x = x + self.image_encoder.positional_embedding.to(x.dtype)  # [16,290,1024]

        x = self.image_encoder.patch_dropout(x) # [16,290,1024]
        x = self.image_encoder.ln_pre(x) # [16,290,1024]

        x = x.permute(1, 0, 2) # [290,16,1024]

        attn_out = []
        seg_patch_tokens = []
        det_patch_tokens = []

        for i in range(24):
            if i + 1 == 12:
                x, attn = self.image_encoder.transformer.resblocks[i](x, attn_mask=None)
                attn_out.append(attn)
            else:
                x, attn_map = self.image_encoder.transformer.resblocks[i](x, attn_mask=None) # x[290,16,1024],
            if (i + 1) in self.features:
                seg_adapt_med, seg_adapt_out = self.seg_adapters[self.features.index(i+1)](x) #  seg_adapt_med[290,16,768], seg_adapt_out[290,16,1024]
                det_adapt_med, det_adapt_out = self.det_adapters[self.features.index(i+1)](x) # det_adapt_med[290,16,768], det_adapt_out[290,16,1024]

                x = 0.8 * x + 0.1 * seg_adapt_out + 0.1 * det_adapt_out # [290,16,1024]

                seg_patch_tokens.append(seg_adapt_med)
                det_patch_tokens.append(det_adapt_med)

        B, C, L = attn_out[0].shape
        H = int(math.sqrt(L-1))
        # out_attn = torch.zeros([H, H]).to(self.device)

        # for i in range(len(attn)):
        #     out_attn = out_attn + attn_out[i][0, 0, 1:].view(H, H)
        x = x.permute(1, 0, 2)

        seg_patch_tokens = [seg_patch_tokens[t].permute(1, 0, 2) for t in range(len(seg_patch_tokens))]
        det_patch_tokens = [det_patch_tokens[t].permute(1, 0, 2) for t in range(len(det_patch_tokens))]

        pooled, tokens = self.image_encoder._global_pool(x)
        pooled = self.image_encoder.ln_post(pooled)

        if self.image_encoder.proj is not None:
            pooled = pooled @ self.image_encoder.proj

        return pooled, seg_patch_tokens, det_patch_tokens




