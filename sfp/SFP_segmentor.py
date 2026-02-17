import torch
import torch.nn as nn
import sys 
sys.path.append("..")
import matplotlib.pyplot as plt
import torch.nn.functional as F
import clip
import os
import numpy as np
from prompts.imagenet_template import openai_imagenet_template, car_template

from mmseg.models.segmentors import BaseSegmentor
from mmseg.models.data_preprocessor import SegDataPreProcessor
from mmengine.structures import PixelData

from mmseg.registry import MODELS

from pamr import PAMR

@MODELS.register_module()
class SFPForSegmentation(BaseSegmentor):
    def __init__(self, clip_path, name_path, device=torch.device('cuda'),
                    pamr_steps=0, pamr_stride=(8, 16), prob_thd=0.0, logit_scale=40, 
                    slide_stride=112, slide_crop=224, area_thd=None, purify=True, pm='SOM',
                    cross_s=3, cross_e=10, res_cls=0.3,
                    sod_energy_thd=0.85, sod_outlier_ratio=0.8, sod_k_min=3, bla_lambda=0.4):
        
        data_preprocessor = SegDataPreProcessor(
            mean=[122.771, 116.746, 104.094],
            std=[68.501, 66.632, 70.323],
            rgb_to_bgr=True)
        super().__init__(data_preprocessor=data_preprocessor)
        self.net, _ = clip.load(clip_path, device=device, jit=False)
        
        self.net.visual.cross_s = cross_s
        self.net.visual.cross_e = cross_e
        self.net.visual.res_cls = res_cls
        self.net.visual.purify = purify
        self.net.visual.pm = pm
        
        # Pass SOD hyperparameters to VisionTransformer
        self.net.visual.sod_energy_thd = sod_energy_thd
        self.net.visual.sod_outlier_ratio = sod_outlier_ratio
        self.net.visual.sod_k_min = sod_k_min
        
        self.bla_lambda = bla_lambda
        
        query_words, self.query_idx = get_cls_idx(name_path)
        self.num_queries = len(query_words)
        self.num_classes = max(self.query_idx) + 1
        self.query_idx = torch.Tensor(self.query_idx).to(torch.int64).to(device)

        query_features = []
        with torch.no_grad():
            for qw in query_words:
                query = clip.tokenize([temp(qw) for temp in openai_imagenet_template]).to(device)
                feature = self.net.encode_text(query)
                feature /= feature.norm(dim=-1, keepdim=True)
                feature = feature.mean(dim=0)
                feature /= feature.norm()
                query_features.append(feature.unsqueeze(0))
        self.query_features = torch.cat(query_features, dim=0)
        
        self.dtype = self.query_features.dtype
        self.logit_scale = logit_scale
        self.prob_thd = prob_thd
        self.area_thd = area_thd
        self.slide_stride = slide_stride
        self.slide_crop = slide_crop
        self.align_corners = False

        if pamr_steps > 0:
            self.pamr = PAMR(pamr_steps, dilations=pamr_stride).to(device)
        else:
            self.pamr = None

    def forward_feature(self, img, logit_size=None):
        if type(img) == list:
            img = img[0]

        image_features = self.net.encode_image(img, return_each=True)
        image_features /= image_features.norm(dim=-1, keepdim=True)
        
        # --- BLA (Bayesian Logit Adjustment) ---
        logit_scale = self.net.logit_scale.exp()
        
        # 1. Global Prior
        # Average of all tokens (or clean tokens if purified)
        f_global = image_features.mean(dim=1, keepdim=True) # [B, 1, D]
        f_global /= (f_global.norm(dim=-1, keepdim=True) + 1e-6)
        
        sim_global = f_global @ self.query_features.T # [B, 1, C]
        logit_global = F.log_softmax(sim_global * logit_scale, dim=-1) # [B, 1, C]
        
        # 2. Local Likelihood
        sim_local = image_features @ self.query_features.T # [B, L, C]
        logit_local = F.log_softmax(sim_local * logit_scale, dim=-1) # [B, L, C]
        
        # 3. Bayesian Fusion
        logit_final = logit_local + self.bla_lambda * logit_global # [B, L, C]
        
        logits = logit_final
        
        patch_size = self.net.visual.patch_size
        w, h = img[0].shape[-2] // patch_size, img[0].shape[-1] // patch_size
        out_dim = logits.shape[-1]
        logits = logits.permute(0, 2, 1).reshape(-1, out_dim, w, h)

        if logit_size == None:
            logits = nn.functional.interpolate(logits, size=img.shape[-2:], mode='bilinear', align_corners=False)
        else:
            logits = nn.functional.interpolate(logits, size=logit_size, mode='bilinear', align_corners=False)
        
        return logits

    def forward_slide(self, img, img_metas, stride=112, crop_size=224):
        """Inference by sliding-window with overlap.
        If h_crop > h_img or w_crop > w_img, the small patch will be used to
        decode without padding.
        """
        if type(img) == list:
            img = img[0].unsqueeze(0)
        if type(stride) == int:
            stride = (stride, stride)
        if type(crop_size) == int:
            crop_size = (crop_size, crop_size)

        h_stride, w_stride = stride
        h_crop, w_crop = crop_size
        batch_size, _, h_img, w_img = img.shape
        out_channels = self.num_queries
        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
        preds = img.new_zeros((batch_size, out_channels, h_img, w_img))
        count_mat = img.new_zeros((batch_size, 1, h_img, w_img))
        for h_idx in range(h_grids):
            for w_idx in range(w_grids):
                y1 = h_idx * h_stride
                x1 = w_idx * w_stride
                y2 = min(y1 + h_crop, h_img)
                x2 = min(x1 + w_crop, w_img)
                y1 = max(y2 - h_crop, 0)
                x1 = max(x2 - w_crop, 0)
                crop_img = img[:, :, y1:y2, x1:x2]
                crop_seg_logit = self.forward_feature(crop_img)
                preds += nn.functional.pad(crop_seg_logit,
                               (int(x1), int(preds.shape[3] - x2), int(y1),
                                int(preds.shape[2] - y2)))

                count_mat[:, :, y1:y2, x1:x2] += 1
        assert (count_mat == 0).sum() == 0

        preds = preds / count_mat
        img_size = img_metas[0]['ori_shape'][:2]
        logits = nn.functional.interpolate(preds, size=img_size, mode='bilinear', align_corners=False)

        if self.pamr:
            img = nn.functional.interpolate(img, size=img_size, mode='bilinear')
            logits = self.pamr(img, logits.to(img.dtype)).to(self.dtype)

        return logits

    def predict(self, inputs, data_samples):
        if data_samples is not None:
            batch_img_metas = [
                data_sample.metainfo for data_sample in data_samples
            ]
        else:
            batch_img_metas = [
                dict(
                    ori_shape=inputs.shape[2:],
                    img_shape=inputs.shape[2:],
                    pad_shape=inputs.shape[2:],
                    padding_size=[0, 0, 0, 0])
            ] * inputs.shape[0]
          
        if self.slide_crop > 0:
            seg_logits = self.forward_slide(inputs, batch_img_metas, self.slide_stride, self.slide_crop)
        else:
            seg_logits = self.forward_feature(inputs, batch_img_metas[0]['ori_shape'])  
        return self.postprocess_result(seg_logits, data_samples)
    
    def postprocess_result(self, seg_logits, data_samples):
        batch_size = seg_logits.shape[0]
        for i in range(batch_size):
            # seg_logits = seg_logits[i] * self.logit_scale  # Removed for BLA as inputs are log-probs
            seg_logits_i = seg_logits[i].softmax(0) # n_queries * w * h

            num_cls, num_queries = max(self.query_idx) + 1, len(self.query_idx)
            if num_cls != num_queries:
                seg_logits_i = seg_logits_i.unsqueeze(0)
                cls_index = nn.functional.one_hot(self.query_idx)
                cls_index = cls_index.T.view(num_cls, num_queries, 1, 1)
                seg_logits_i = (seg_logits_i * cls_index).max(1)[0]
                seg_pred = seg_logits_i.argmax(0, keepdim=True)
            else:
                seg_pred = seg_logits_i.argmax(0, keepdim=True)

            if self.area_thd is not None:
                # Force segmentations with area < self.area_thd to 0 (background)
                predictions = nn.functional.one_hot(seg_logits_i.argmax(0), num_cls).to(seg_logits_i.dtype)
                area_pred = predictions[:, :, 1:].sum((0, 1), keepdim=True)  # prone background
                area_pred = (area_pred > self.area_thd * area_pred.sum()).to(seg_logits_i.dtype)          
                seg_logits_i[1:] *= area_pred.transpose(0, -1)
            
            seg_pred = seg_logits_i.argmax(0, keepdim=True)
            seg_pred[seg_logits_i.max(0, keepdim=True)[0] < self.prob_thd] = 0
            
            if data_samples is None:
                return seg_pred
            else:
                data_samples[i].set_data({
                    'seg_logits':
                        PixelData(**{'data': seg_logits_i}),
                    'pred_sem_seg':
                        PixelData(**{'data': seg_pred})
                })

        return data_samples
    
    def _forward(data_samples):
        """
        """
    
    def inference(self, img, batch_img_metas):
        """
        """

    def encode_decode(self, inputs, batch_img_metas):
        """
        """
    
    def extract_feat(self, inputs):
        """
        """
    
    def loss(self, inputs, data_samples):
        """
        """

def get_cls_idx(path):
    with open(path, 'r') as f:
        name_sets = f.readlines()
    num_cls = len(name_sets)

    class_names, class_indices = [], []
    for idx in range(num_cls):
        names_i = name_sets[idx].split(', ')
        class_names += names_i
        class_indices += [idx for _ in range(len(names_i))]
    class_names = [item.replace('\n', '') for item in class_names]
    return class_names, class_indices