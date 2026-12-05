from contextlib import nullcontext
import functools
import torch
import torch.nn as nn
from networks.base_model import BaseModel, init_weights
import sys
from models import get_model


def build_loss(name):
    return {'bce': nn.BCEWithLogitsLoss, 'mse': nn.MSELoss,
            'l1': nn.L1Loss, 'huber': nn.SmoothL1Loss}[name]()


def _make_grad_scaler():
    if hasattr(getattr(torch, 'amp', None), 'GradScaler'):
        return torch.amp.GradScaler('cuda')
    return torch.cuda.amp.GradScaler()


class Trainer(BaseModel):
    def name(self):
        return 'Trainer'

    def __init__(self, opt):
        super(Trainer, self).__init__(opt)
        self.opt = opt  
        self.model = get_model(opt.arch, 1, opt.select_k, True,
                                layer_range=getattr(opt, 'layer_range', (11, 20)),
                                ffn_dim=getattr(opt, 'ffn_dim', None),
                                head_dim=getattr(opt, 'head_dim', None),
                                origin_mode=getattr(opt, 'origin_mode', 'cls'),
                                delta_mode=getattr(opt, 'delta_mode', 'diff'))
        # torch.nn.init.normal_(self.model.fc.weight.data, 0.0, opt.init_gain)

        if opt.fix_backbone:
            params = []
            for _, p in self.model.named_parameters():
                if p.requires_grad: 
                    params.append(p) 
        else:
            print("Your backbone is not fixed. Are you sure you want to proceed? If this is a mistake, enable the --fix_backbone command during training and rerun")
            import time 
            time.sleep(3)
            params = self.model.parameters()

        

        if opt.optim == 'adam':
            self.optimizer = torch.optim.AdamW(params, lr=opt.lr, betas=(opt.beta1, 0.999), weight_decay=opt.weight_decay)
        elif opt.optim == 'sgd':
            self.optimizer = torch.optim.SGD(params, lr=opt.lr, momentum=0.0, weight_decay=opt.weight_decay)
        else:
            raise ValueError("optim should be [adam, sgd]")

        self.loss_fn = build_loss(getattr(opt, 'loss', 'bce'))  # 'bce' = original detection behaviour
        self.use_amp = bool(getattr(opt, 'amp', False)) and self.device.type == 'cuda'
        self.scaler = _make_grad_scaler() if self.use_amp else None

        self.model.to(self.device)
        if getattr(opt, 'ddp', False):
            self.model = nn.parallel.DistributedDataParallel(
                self.model, device_ids=[self.device.index], output_device=self.device.index
            )
        


    def adjust_learning_rate(self, min_lr=1e-6):
        # (the original referenced a non-existent `layer_selector` and had a signature
        #  that train.py never matched, so the first LR drop would have crashed)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] /= 10.
            if param_group['lr'] < min_lr:
                return False
        return True


    def set_input(self, input):
        self.input = input[0].to(self.device, non_blocking=True)
        self.label = input[1].to(self.device, non_blocking=True).float()


    def _autocast(self):
        if self.use_amp:
            return torch.autocast(device_type='cuda', dtype=torch.float16)
        return nullcontext()

    def forward(self):
        with self._autocast():
            out = self.model(self.input)
        self.output = out.view(-1).unsqueeze(1).float()

    def get_loss(self):
        return self.loss_fn(self.output.squeeze(1).float(), self.label)

    def optimize_parameters(self):
        self.forward()
        self.loss = self.get_loss()
        self.optimizer.zero_grad()
        if self.scaler is not None:
            self.scaler.scale(self.loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.loss.backward()
            self.optimizer.step()



