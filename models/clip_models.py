from .clip import clip 
from PIL import Image
import torch.nn as nn
import torch.nn.functional as F
import torch
from .vision_transformer import vit_l_16


CHANNELS = {
    "RN50" : 1024,
    "ViT-L/14" : 768,
}

import torch
import torch.nn as nn


class Hook:
    def __init__(self, name, module):
        self.name = name
        self.hook = module.register_forward_hook(self.hook_fn)

    def hook_fn(self, module, input, output):
        self.input = input
        self.output = output

    def close(self):
        self.hook.remove()



class LayerSelector(nn.Module):
    def __init__(self, num_layers, select_k, cnt, training, 
                 initial_tau=1.0, final_tau=0.1, anneal_steps=1000):
        super(LayerSelector, self).__init__()
        
        self.num_choices = num_layers - select_k + 1
        if self.num_choices <= 0:
            raise ValueError(f"select_k ({select_k}) 必须小于或等于 num_layers ({num_layers})")
            
        self.num_layers = num_layers
        self.select_k = select_k
        
        # 为每个可能的起始点设置一个可学习的 logit
        self.logits = nn.Parameter(torch.randn(self.num_choices))
        
        self.cnt = cnt
        
        self.is_training_mode = training # 存储训练标志
        self.initial_tau = initial_tau
        self.final_tau = final_tau
        self.anneal_steps = anneal_steps
        self.current_tau = initial_tau

    def _update_tau(self):
        if self.is_training_mode:
            self.cnt['selector_step'] += 1
            step = self.cnt['selector_step']
            
            ratio = min(1.0, step / self.anneal_steps)
            self.current_tau = self.initial_tau - (self.initial_tau - self.final_tau) * ratio
        else:
            self.current_tau = self.final_tau 

    def forward(self, all_features):
        # self._update_tau()
        
        batch_size = all_features.shape[0]

        if self.training:
            expanded_logits = self.logits.unsqueeze(0).expand(batch_size, -1)
            selection_probs = F.gumbel_softmax(expanded_logits,
                                               tau=self.current_tau,
                                               hard=True,
                                               dim=-1)
        else:
            # eval: pick the arg-max window instead of sampling, so predictions are deterministic
            best = self.logits.argmax()
            selection_probs = F.one_hot(best, self.num_choices).to(all_features.dtype)
            selection_probs = selection_probs.unsqueeze(0).expand(batch_size, -1).contiguous()

        all_windows = []
        for i in range(self.num_choices):
            # 提取从 i 到 i + select_k 的窗口
            window = all_features[:, i : i + self.select_k, :]
            all_windows.append(window)
        
        # stacked_windows shape: [B, num_choices, select_k, D]
        stacked_windows = torch.stack(all_windows, dim=1)
        
        # [B, num_choices] -> [B, num_choices, 1, 1]
        selection_probs_expanded = selection_probs.view(batch_size, self.num_choices, 1, 1)
        
        weighted_windows = stacked_windows * selection_probs_expanded
        # print(selection_probs_expanded)
        
        selected_features = torch.sum(weighted_windows, dim=1)
        
        return selected_features, selection_probs


def _gram_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Normalized channel Gram matrix A^T B / seq_len over [B, seq_len, D] -> [B, D, D]."""
    gram = torch.matmul(a.float().transpose(-1, -2), b.float()) / a.size(1)
    d = gram.size(-1)
    return F.layer_norm(gram, (d, d)).to(a.dtype)


class CLIPModel(nn.Module):
    def __init__(self, name, num_classes=1, select_num=5, training=True, cnt={},
                 layer_range=(11, 20), ffn_dim=None, head_dim=None,
                 origin_mode='cls', delta_mode='diff'):
        super(CLIPModel, self).__init__()

        if origin_mode not in ('cls', 'gram', 'none'):
            raise ValueError(f"origin_mode must be 'cls', 'gram', or 'none', got {origin_mode!r}")
        if delta_mode not in ('diff', 'cross_gram', 'none'):
            raise ValueError(f"delta_mode must be 'diff', 'cross_gram', or 'none', got {delta_mode!r}")
        if origin_mode == 'none' and delta_mode == 'none':
            raise ValueError("origin_mode and delta_mode cannot both be 'none'")
        if delta_mode != 'none' and select_num < 2:
            raise ValueError(f"delta_mode={delta_mode!r} requires select_k >= 2, got {select_num}")
        self.origin_mode = origin_mode
        self.delta_mode = delta_mode

        print(name)
        self.model, self.preprocess = clip.load(name, device="cpu") # self.preprecess will not be used during training, which is handled in Dataset class 

        self.cnt = cnt
        
        self.model.requires_grad_(False)
        
        self.hooks = []
        # hooked ViT blocks are [layer_range[0], layer_range[1]) -- (11, 20) is the paper's setting
        for i in range(*layer_range) :
            self.hooks.append(Hook(f'block_{i}', self.model.visual.transformer.resblocks[i]))
    
        # span = 2
        proj_dim = self.model.visual.transformer.width  # 1024 for ViT-L/14, 768 for ViT-B/16
        d_model = proj_dim if head_dim in (None, 0) else head_dim
        nhead = 8
        if d_model <= 0 or d_model % nhead != 0:
            raise ValueError(
                f"head_dim must be a positive multiple of {nhead} (or 0/None for native width {proj_dim}), got {head_dim}"
            )
        self.sequence_length = len(self.hooks)

        self.selector = LayerSelector(num_layers=self.sequence_length, select_k=select_num, cnt=cnt,training=True)
        self.input_proj = (
            nn.Sequential(nn.Linear(proj_dim, d_model), nn.LayerNorm(d_model))
            if d_model != proj_dim
            else None
        )
        
        self.origin_pos_embedding = (
            nn.Embedding(d_model if origin_mode == 'gram' else select_num, d_model)
            if origin_mode != 'none'
            else None
        )
        self.delta_pos_embedding = (
            nn.Embedding(d_model if delta_mode == 'cross_gram' else select_num - 1, d_model)
            if delta_mode != 'none'
            else None
        )

        self.origin_cls = nn.Parameter(torch.randn(1, 1, d_model)) if origin_mode != 'none' else None
        self.delta_cls = nn.Parameter(torch.randn(1, 1, d_model)) if delta_mode != 'none' else None
        
        dim_feedforward = d_model * 4 if ffn_dim is None else ffn_dim
        if dim_feedforward <= 0:
            raise ValueError(f"ffn_dim must be positive, got {dim_feedforward}")

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.3,
            activation='gelu',
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

        head_in = d_model * ((origin_mode != 'none') + (delta_mode != 'none'))
        self.classification_head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, num_classes)
        )

    def extract_cls_features(self):
        tensors = []
        for hook in self.hooks:
            x_out = hook.output[0, :, :]  # [B, D]
            
            tensors.append(x_out)
        g = torch.stack(tensors, dim=1)  # [B, num_layers, D]
        selected_features, _ = self.selector(g)
        return selected_features, tensors[-1]

    def self_attention(self, cls_features, delta=False):
        mode = self.delta_mode if delta else self.origin_mode
        if mode == 'none':
            raise RuntimeError(f"Cannot run {'delta' if delta else 'origin'} branch when mode is 'none'")
        if delta:
            selected_features = (
                _gram_matrix(cls_features[:, :-1, :], cls_features[:, 1:, :])
                if self.delta_mode == 'cross_gram'
                else cls_features[:, 1:, :] - cls_features[:, :-1, :]
            )
            pos_table, cls_token = self.delta_pos_embedding, self.delta_cls
        else:
            selected_features = (
                _gram_matrix(cls_features, cls_features)
                if self.origin_mode == 'gram'
                else cls_features
            )
            pos_table, cls_token = self.origin_pos_embedding, self.origin_cls

        pos_emb = pos_table(torch.arange(selected_features.size(1), device=selected_features.device))

        # --- 3. 加位置嵌入与 CLS token ---
        batch_size = selected_features.size(0)
        pos_emb = pos_emb.unsqueeze(0).expand(batch_size, -1, -1)
        g = selected_features + pos_emb
        # g = selected_features

        cls = cls_token.expand(batch_size, -1, -1)
        g = torch.cat((cls, g), dim=1)

        # --- 4. Transformer 编码 ---
        transformer_output = self.encoder(g)

        
        return transformer_output

    def forward(self, x, return_feature=False):
        # --- 原始代码部分 ---
        features = self.model.encode_image(x)
        cls_features, sem_output = self.extract_cls_features()
        if return_feature:
            return features   
        
        if self.input_proj is not None:
            cls_features = self.input_proj(cls_features)

        branches = []
        if self.origin_mode != 'none':
            branches.append(self.self_attention(cls_features, False)[:, 0, :])
        if self.delta_mode != 'none':
            branches.append(self.self_attention(cls_features, True)[:, 0, :])

        head_in = torch.cat(branches, dim=1) if len(branches) > 1 else branches[0]
        logits = self.classification_head(head_in) # logits -> [batch_size, num_classes]
        return logits

