import functools
import torch
import torch.nn as nn
from networks.base_model import BaseModel, init_weights
import sys
from models import get_model

def build_loss(name):
    return {'bce': nn.BCEWithLogitsLoss, 'mse': nn.MSELoss,
            'l1': nn.L1Loss, 'huber': nn.SmoothL1Loss}[name]()


class Trainer(BaseModel):
    def name(self):
        return 'Trainer'

    def __init__(self, opt):
        super(Trainer, self).__init__(opt)
        self.opt = opt  
        self.model = get_model(opt.arch, 1, opt.select_k, True,
                                layer_range=getattr(opt, 'layer_range', (11, 20)),
                                ffn_dim=getattr(opt, 'ffn_dim', None))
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


    def forward(self):
        self.output = self.model(self.input)
        self.output = self.output.view(-1).unsqueeze(1)


    def get_loss(self):
        return self.loss_fn(self.output.squeeze(1), self.label)

    def optimize_parameters(self):
        self.forward()
        self.loss = self.loss_fn(self.output.squeeze(1), self.label)
        self.optimizer.zero_grad()
        self.loss.backward()
        self.optimizer.step()



