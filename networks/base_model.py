import os
import torch
import torch.nn as nn
from torch.nn import init
from torch.optim import lr_scheduler


class BaseModel(nn.Module):
    def __init__(self, opt):
        super(BaseModel, self).__init__()
        self.opt = opt
        self.total_steps = 0
        self.save_dir = os.path.join(opt.checkpoints_dir, opt.name)
        self.device = torch.device('cuda:{}'.format(opt.gpu_ids[0])) if opt.gpu_ids else torch.device('cpu')

    @property
    def raw_model(self):
        return self.model.module if hasattr(self.model, 'module') else self.model

    def save_networks(self, save_filename):
        save_path = os.path.join(self.save_dir, save_filename)

        target = self.raw_model
        model_sd = target.state_dict()
        if getattr(self.opt, 'save_trainable_only', False):
            # the frozen CLIP backbone is ~1.7 GB in fp32 and identical in every checkpoint
            trainable = {n for n, p in target.named_parameters() if p.requires_grad}
            model_sd = {k: v for k, v in model_sd.items() if k in trainable}

        # serialize model and optimizer to dict
        state_dict = {
            'model': model_sd,
            'optimizer' : self.optimizer.state_dict(),
            'total_steps' : self.total_steps,
        }
        if getattr(self, 'scaler', None) is not None and self.scaler.is_enabled():
            state_dict['scaler'] = self.scaler.state_dict()

        torch.save(state_dict, save_path)


    def load_networks(self, path):
        """Load a checkpoint written by save_networks (full or trainable-only)."""
        ckpt = torch.load(path, map_location='cpu')
        target = self.raw_model
        model_sd = {
            (k[7:] if k.startswith('module.') else k): v for k, v in ckpt['model'].items()
        }
        missing, unexpected = target.load_state_dict(model_sd, strict=False)
        trainable = {n for n, p in target.named_parameters() if p.requires_grad}
        if unexpected or (trainable & set(missing)):
            raise RuntimeError(f'bad checkpoint {path}: unexpected={unexpected[:3]} '
                               f'missing_trainable={sorted(trainable & set(missing))[:3]}')
        if 'scaler' in ckpt and getattr(self, 'scaler', None) is not None and self.scaler.is_enabled():
            self.scaler.load_state_dict(ckpt['scaler'])

    def eval(self):
        self.model.eval()

    def test(self):
        with torch.no_grad():
            self.forward()


def init_weights(net, init_type='normal', gain=0.02):
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm2d') != -1:
            init.normal_(m.weight.data, 1.0, gain)
            init.constant_(m.bias.data, 0.0)

    print('initialize network with %s' % init_type)
    net.apply(init_func)
