
import math
import random
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple
from numpy import pad
import torch
from torch import nn
from torch.nn import functional as F
from random import randint
from torch.cuda.amp import autocast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms, box_iou

from lib.regionprop import box_xyxy_clamp, box_merge


import warnings

# 忽略所有警告
warnings.filterwarnings("ignore")

ER = 8


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    
    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings
        
class SuppportRegionNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, has_input_mask=False, num_layers=3, dropout=0.5, 
                mask_temperature=0.1,ex = False # embedding | class
    ):
        super().__init__()
        self.ex = ex
        
        self.has_input_mask = has_input_mask
        start_mask_dim = 1 if has_input_mask else 0
        start_mask_dim = start_mask_dim if not self.ex else 1
        self.mask_temperature = mask_temperature
    
        self.main_layers = nn.ModuleList()
        self.mask_layers = nn.ModuleList()
            
        self.dropout = nn.Dropout(p=dropout)
        self.num_layers = num_layers
    
        for i in range(num_layers):
            channels = input_dim if i == 0 else hidden_dim
            self.main_layers.append(nn.Sequential(
                nn.Conv2d(channels + start_mask_dim, hidden_dim, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(),
            ))
    
            self.mask_layers.append(nn.Conv2d(hidden_dim, 1, kernel_size=3, stride=1, padding=1))
            
            start_mask_dim += 1 if not self.ex else 2
    
        #改==============================================
        if ex:
            self.xt_layers = nn.ModuleList()
            self.xt_mask_layers = nn.ModuleList()
            xt_hidden_dim = 512
            for i in range(num_layers):
                channels = input_dim if i == 0 else xt_hidden_dim
                self.xt_layers.append(nn.Sequential(
                    nn.Conv2d(channels, xt_hidden_dim, kernel_size=3, stride=1, padding=1),
                    nn.BatchNorm2d(xt_hidden_dim),
                    nn.ReLU(),
                ))
                self.xt_mask_layers.append(nn.Conv2d(xt_hidden_dim, 1, kernel_size=3, stride=1, padding=1))
                
            self.block_time_mlp = nn.ModuleList([
                nn.Sequential(nn.SiLU(), nn.Linear(512 * 4, input_dim * 2)),
                nn.Sequential(nn.SiLU(), nn.Linear(512 * 4, 512 * 2)),
                nn.Sequential(nn.SiLU(), nn.Linear(512 * 4, 512 * 2)),
            ])


        out_layer_dim = 512 if self.ex else 256
        
        self.out_layer = nn.Sequential(
                        nn.Conv2d(out_layer_dim, 512, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(512),nn.ReLU(),
                        nn.Conv2d(512, 512, kernel_size=1, stride=1, padding=0),)
        '''
        self.pj_xt =  nn.Sequential(
                    nn.Linear(1024, 4096),nn.LayerNorm(4096),nn.ReLU(),
                    nn.Linear(4096, 4096),nn.LayerNorm(4096),nn.ReLU(),
                    nn.Linear(4096, 4096),nn.LayerNorm(4096),nn.ReLU(),
                    nn.Linear(4096, 512),
                )
            
        self.pj_latent = nn.Sequential(
                        nn.Linear(768, 4096),nn.LayerNorm(4096),nn.ReLU(),
                        nn.Linear(4096, 4096),nn.LayerNorm(4096),nn.ReLU(),
                        nn.Linear(4096, 512),
            )
        '''        
        self.class_xt = nn.Linear(512, 1)
    
                
        #====================================================================
        # more proj for regression
        
        self.class_proj = nn.Linear(hidden_dim, 1)
    
    def forward(self, x_embedding, xt, t_emb, num_actives = 1, mask=None, sub_embeddings = None):
        masks = []
        if self.has_input_mask:
                assert mask is not None 
                masks.append(mask.float())
            
        outputs = []
        embedding = x_embedding
        if self.ex:xt_masks = []
        for i in range(self.num_layers):
            if self.ex:
                scale_shift  = self.block_time_mlp[i](t_emb)
                _,emb_size = scale_shift.shape
                scale_shift = scale_shift[:, None, :].expand(-1,num_actives,-1).reshape(-1, emb_size)
                scale_shift  = scale_shift[:, :, None, None].expand(-1,-1,embedding.shape[2],embedding.shape[3])
                scale, shift = scale_shift .chunk(2, dim=1)
                sub_embeddings = sub_embeddings * (scale + 1) + shift
                sub_embeddings = self.xt_layers[i](sub_embeddings)
                xt_mask = self.xt_mask_layers[i](sub_embeddings)
                xt_masks.append(xt_mask)
                embedding = torch.cat([embedding,] + xt_masks, dim=1)
                
            if len(masks) > 0:
                embedding = torch.cat([embedding,] + masks, dim=1)
            embedding = self.main_layers[i](embedding)
            
            # merge2 (bad)
            # embedding = self.dropout(embedding)
    
            mask_logits = self.mask_layers[i](embedding) / self.mask_temperature
            mask_weights = mask_logits.sigmoid()
            masks.insert(0, mask_weights) 
    
            out = {}
    
            # -------- classification -------- #
            mask_weights = mask_weights / mask_weights.sum(dim=[2, 3], keepdim=True)
            mid_latent = (embedding * mask_weights).sum(dim=[2, 3])
            
            # dropout
            latent = self.dropout(mid_latent)
                
            out['class'] = self.class_proj(latent)
            outputs.append(out)
            
        results = [o['class'] for o in outputs]
        sub_embeddings = sub_embeddings if self.ex else embedding
        sub_out = self.out_layer(sub_embeddings)
        sub_out = sub_out.sum(dim=[2, 3])
        xt_latent = torch.cat([sub_out,xt],-1)
        xt_latent = xt + self.pj_xt(xt_latent)
        latent = torch.cat([mid_latent, xt_latent],-1)
        latent = mid_latent + self.pj_latent(latent)
        latent = self.dropout(latent)
        xt_cls = self.class_xt(latent)
        results.append(xt_cls)
        
               
        if not self.training:
            results = results[-1]
        return results, latent
    
def box_cxcywh_to_xyxy(bbox) -> torch.Tensor:
    cx, cy, w, h = bbox.unbind(-1)
    new_bbox = [(cx - 0.5 * w), (cy - 0.5 * h), (cx + 0.5 * w), (cy + 0.5 * h)]
    return torch.stack(new_bbox, dim=-1)


def box_xyxy_to_cxcywh(bbox) -> torch.Tensor:
    x0, y0, x1, y1 = bbox.unbind(-1)
    new_bbox = [(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0), (y1 - y0)]
    return torch.stack(new_bbox, dim=-1)

class MSRCM(nn.Module):
    def __init__(self,cls_input_dim, bg_input_dim, hidden_dim, num_cls_layers, roi_align, cls_temp):
        super().__init__()
        self.cls_temp = cls_temp
        self.roi_align = roi_align
        self.per_cls_cnn = SuppportRegionNet(cls_input_dim, hidden_dim, num_layers=num_cls_layers, ex = True)
        self.bg_cnn = SuppportRegionNet(bg_input_dim, hidden_dim, num_layers=num_cls_layers)

        self.c_erf = nn.Sequential(
                nn.Conv2d(1024, 512, kernel_size=1, stride=1, padding=0),nn.BatchNorm2d(512),nn.ReLU(),
                nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(512),nn.ReLU(),
                nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(512),nn.ReLU(),
                nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(512),nn.ReLU(),
        )

        self.pj_erf_cls = nn.Conv2d(512, 384, kernel_size=1, stride=1, padding=0)
        
        self.c_extract_cls = nn.Sequential(
            nn.Conv2d(384 * 2, 384, kernel_size=1, stride=1, padding=0),nn.BatchNorm2d(384),nn.ReLU(),
            nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(384),nn.ReLU(),
            nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1),nn.BatchNorm2d(384),nn.ReLU(),
            nn.Conv2d(384, 384, kernel_size=1, stride=1, padding=0),
        )
            
        self.num_timesteps = 1000
    
            
        self.time_mlp = nn.Sequential(
                SinusoidalPositionEmbeddings(512),
                nn.Linear(512,2048),
                nn.GELU(),
                nn.Linear(2048, 2048),
        )
    
    def forward_erf_rois(self, rois, expand_rate, num_active_classes, patch_tokens):
        large_rois = rois.clone()
        
        #》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》
        xywh = box_xyxy_to_cxcywh(large_rois[:,1:])
        xywh[:, 2:] =  xywh[:, 2:]  * expand_rate
        large_rois[:,1:] = box_cxcywh_to_xyxy(xywh)
        
        #large_rois[:,1:]  =  large_rois[:,1:] * expand_rate
        #<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

        
        large_roi_features = self.roi_align(patch_tokens, large_rois)
        erf_roi_features = self.c_erf(large_roi_features)        
        N, _, S, _ = erf_roi_features.shape

        erf_roi_features_cls = self.pj_erf_cls(erf_roi_features)
        #erf_roi_features_bg = self.pj_erf_bg(erf_roi_features)

        
        Dcls = erf_roi_features_cls.shape[1]
        #Dbg = erf_roi_features_bg.shape[1]
        
        
        erf_roi_features_cls = erf_roi_features_cls.unsqueeze(1).expand(-1,num_active_classes,-1,-1,-1).reshape(N * num_active_classes, Dcls, S, S)
        
        #erf_roi_features_bg = erf_roi_features_bg.unsqueeze(1).expand(-1,1,-1,-1,-1).reshape(N * 1, Dbg, S, S)
        return erf_roi_features_cls#, erf_roi_features_bg
    
    def pre_forward(self, bs, timestep, rois, num_active_classes, patch_tokens, per_cls_input, bg_per_cls_input):
        t_emb = self.time_mlp(timestep)
    
        expand_rate = ER - (ER-1) * (timestep /  self.num_timesteps)
        expand_rate = expand_rate[:,None].expand(-1,2)
        erf_roi_features_cls = self.forward_erf_rois(rois, expand_rate, num_active_classes, patch_tokens)
        
        #per_cls_input            
        feature_inputs = torch.cat([erf_roi_features_cls, per_cls_input], 1)
        sub_embeddings = self.c_extract_cls(feature_inputs)
        
        xt = torch.randn([per_cls_input.shape[0], 512], device = per_cls_input.device)
        xt_bg = torch.randn([ bg_per_cls_input.shape[0], 512], device = bg_per_cls_input.device)
       
        # (Nxclasses) x 1
        cls_logits, latent = self.per_cls_cnn(per_cls_input, xt, t_emb, num_active_classes, sub_embeddings = sub_embeddings)
        bg_logits, bg_latent = self.bg_cnn(bg_per_cls_input, xt_bg, t_emb)
        

        if isinstance(cls_logits, list):
            cls_logits = [v.reshape(bs, num_active_classes) for v in cls_logits]
        else:
            cls_logits = cls_logits.reshape(bs, num_active_classes)
                
        if isinstance(bg_logits, list):
            logits = []
            for c,b in zip(cls_logits, bg_logits):
                logits.append(torch.cat([c, b], dim=1) / self.cls_temp)
        else:
            # N x (classes + 1)
            logits = torch.cat([cls_logits, bg_logits], dim=1)
            logits = logits / self.cls_temp
        return logits, latent, 

    def reg_forward(self, pred_rois, gt_rois=None, img_h=-1, img_w=-1, pooler_size=14, timesteps = None):
        device = pred_rois.device
        N = len(pred_rois)
        assert img_h > 0 and img_w > 0
        if gt_rois is not None:
            assert len(pred_rois) == len(gt_rois)
        expand_rate = 8 - 7 * (timesteps /  self.num_timesteps)
        expand_rate =  torch.sqrt(expand_rate)

        
        tmp = box_xyxy_to_cxcywh(pred_rois)
        tmp[:, 2] *= expand_rate
        tmp[:, 3] *= expand_rate

        expanded_rois = box_cxcywh_to_xyxy(tmp)
        expanded_rois = box_xyxy_clamp(expanded_rois, h=img_h, w=img_w)

        # gt guarantee expansion
        if gt_rois is not None:
            gt_expanded_rois = box_merge(pred_rois, gt_rois) # N x 4
            final_rois = box_merge(expanded_rois, gt_expanded_rois)
            covered_flag = torch.all(final_rois == expanded_rois, dim=1)
        else:
            final_rois = expanded_rois
            covered_flag = None
        
        x, y = torch.arange(pooler_size, device=device), torch.arange(pooler_size, device=device)
        x, y = x[None, ...].repeat(N, 1), y[None, ...].repeat(N, 1) # N x K
        start_point = final_rois[:, :2] # left top
        wh = box_xyxy_to_cxcywh(final_rois)[:, 2:]
        grid_step = wh / pooler_size
        init_grid_step = grid_step / 2
        
        x = x * grid_step[:, :1] + init_grid_step[:, :1] + start_point[:, :1] # N x K
        y = y * grid_step[:, 1:] + init_grid_step[:, 1:] + start_point[:, 1:] # N x K
    
        mask_w = (x >= pred_rois[:, 0].unsqueeze(1)) & (x <= pred_rois[:, 2].unsqueeze(1)) 
        mask_h = (y >= pred_rois[:, 1].unsqueeze(1)) & (y <= pred_rois[:, 3].unsqueeze(1))
        pred_roi_mask = mask_h.reshape(N, -1, 1) * mask_w.reshape(N, 1, -1)
    
        if gt_rois is not None:
            mask_w = (x >= gt_rois[:, 0].unsqueeze(1)) & (x <= gt_rois[:, 2].unsqueeze(1)) 
            mask_h = (y >= gt_rois[:, 1].unsqueeze(1)) & (y <= gt_rois[:, 3].unsqueeze(1))
            gt_roi_mask = mask_h.reshape(N, -1, 1) * mask_w.reshape(N, 1, -1)
        else:
            gt_roi_mask = None
        return final_rois, pred_roi_mask, gt_roi_mask, covered_flag
    def forward(self, bs, rois,num_classes, num_active_classes, patch_tokens, per_cls_input, bg_per_cls_input, class_indices):
        #print('class', num_classes, num_active_classes)
        if self.training:
            timestep = torch.randint(0, self.num_timesteps, (rois.shape[0],), device=per_cls_input.device).long()
            logits, latent,  = self.pre_forward(bs,timestep, rois, num_active_classes, patch_tokens, \
                                                              per_cls_input, bg_per_cls_input)
        else:
            logits_ct = [None] * 5
            vcs = []
            timestep = (torch.zeros(rois.shape[0], device=per_cls_input.device)*1000).long()
                    
            bg = torch.ones(class_indices.shape[0],1) * num_classes
            class_indices_my = torch.cat([class_indices,bg.to(class_indices.device)],-1)
                    
            for i in range(5):
                timestep_ct = (timestep + self.num_timesteps//5 * i + 1) % self.num_timesteps
                logits_ct[i], latent_ct,  = self.pre_forward(bs,timestep_ct, rois, num_active_classes, patch_tokens, \
                                                                      per_cls_input, bg_per_cls_input)
                softmax_logits_ct = F.softmax(logits_ct[i], -1)
                v, ix = softmax_logits_ct.max(-1)
                c = torch.gather(class_indices_my, 1, ix.unsqueeze(1)).squeeze(1)
                vcs.append(torch.cat([v[None,:], c[None,:],timestep_ct[None, :]],0)[None, ...])
                logits_ct[i] = logits_ct[i][None,:]

            dets = torch.cat(vcs,0).permute(-1,0,1)
            logits_ct = torch.cat(logits_ct, 0 )
            exp_idx = torch.where(dets[...,1].std(-1)==0)[0]
            nexp_idx = torch.where(dets[...,1].std(-1)!=0)[0]
            nequ_dets = dets[nexp_idx]
            dets_idx = torch.zeros(dets.shape[0], device = per_cls_input.device).long()

            freq_obj_idx, _ = torch.mode(nequ_dets[...,1], dim=1)
            has_80 = (nequ_dets[...,1] == num_classes).any(dim=1)  # [256], bool
            freq_obj_idx[has_80] = num_classes
                        
            tmp_scores = torch.zeros_like(nequ_dets[...,1], device = per_cls_input.device)#.long()
            cidx = nequ_dets[...,1] == freq_obj_idx.unsqueeze(-1).expand(-1,5)
            tmp_scores[cidx] = nequ_dets[...,0][cidx]
                        
            argmax_tmp_idx = tmp_scores.argmax(-1)
            dets_idx[nexp_idx] = argmax_tmp_idx
                        
            #处理时间步长结果相同的样本
            dets_idx[exp_idx] = dets[exp_idx][...,0].argmax(-1)
            #索引
            #print(dets_idx.shape,all_logits.shape)
            logits = torch.gather(logits_ct, 0, dets_idx.view(1,-1,1).expand(-1,-1,11)).squeeze(0)
            reg_timesteps = dets_idx * 249
        return logits
