"""Train LTD for NR-IQA (regression on MOS).

Example:
    python train_iqa.py --name koniq_ltd --dataset_root /data/iqa \
        --train_sets KonIQ-10k --eval_sets KonIQ-10k SPAQ LIVE_Challenge --download
"""
import argparse
import json
import os
import random
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from tensorboardX import SummaryWriter

from iqa.data import build_loaders
from iqa.engine import evaluate, mean_of
from networks.trainer import Trainer
import util


def get_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    # experiment
    p.add_argument('--name', required=True)
    p.add_argument('--checkpoints_dir', default='./checkpoints')
    p.add_argument('--seed', type=int, default=3000)
    # data
    p.add_argument('--dataset_root', default='./data', help='where iqadataset stores / finds the datasets')
    p.add_argument('--download', action='store_true', help='let iqadataset download missing datasets')
    p.add_argument('--train_sets', nargs='+', default=['KonIQ-10k'], help='iqadataset names')
    p.add_argument('--eval_sets', nargs='*', default=[], help='extra test sets (cross-dataset if not in --train_sets)')
    p.add_argument('--split_dir', default='./splits')
    p.add_argument('--split_seed', type=int, default=0)
    p.add_argument('--split_csv', nargs='*', default=[], metavar='NAME=PATH',
                   help='official split CSVs (columns image_name,set), e.g. KonIQ-10k=koniq10k_distributions_sets.csv; '
                        'overrides the random split for that dataset')
    p.add_argument('--split_ratios', type=float, nargs=3, default=[0.8, 0.1, 0.1], metavar=('TRAIN', 'VAL', 'TEST'))
    p.add_argument('--crop', type=int, default=224)
    p.add_argument('--resize_short', type=int, default=0, help='resize short side first; 0 = keep native resolution')
    p.add_argument('--test_grid', type=int, default=3, help='eval uses test_grid x test_grid crops per image (1 = center crop)')
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--eval_batch_size', type=int, default=16, help='images per batch at eval (x test_grid^2 crops)')
    # model
    p.add_argument('--arch', default='CLIP:ViT-L/14')
    p.add_argument('--select_k', type=int, default=5)
    p.add_argument('--layer_start', type=int, default=11, help='first hooked ViT block')
    p.add_argument('--layer_end', type=int, default=20, help='one past the last hooked ViT block')
    p.add_argument('--head_dim', type=int, default=256,
                   help='bottleneck width before the Transformer head (0 = native ViT width)')
    p.add_argument('--ffn_dim', type=int, default=512,
                   help='Transformer FFN hidden dimension (upstream detection uses 4*d_model)')
    p.add_argument('--origin_mode', default='cls', choices=['cls', 'gram', 'none'],
                   help='first branch input: layer CLS tokens (cls), self-Gram C^T @ C (gram), or none')
    p.add_argument('--delta_mode', default='diff', choices=['diff', 'cross_gram', 'none'],
                   help='second branch input: adjacent difference (diff), outer-product cross-Gram (cross_gram), or none')
    # optimisation
    p.add_argument('--loss', default='mse', choices=['mse', 'l1', 'huber'])
    p.add_argument('--optim', default='adam', choices=['adam', 'sgd'])
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--beta1', type=float, default=0.9)
    p.add_argument('--weight_decay', type=float, default=0.0)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--patience', type=int, default=3, help='epochs without val-SRCC gain before lr /= 10')
    p.add_argument('--min_lr', type=float, default=1e-6, help='stop once lr would fall below this')
    p.add_argument('--no_amp', action='store_true',
                   help='disable fp16 automatic mixed precision (autocast) on CUDA')
    return p.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def setup_distributed():
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    if world_size <= 1:
        return False, 0, 0, 1
    if not torch.cuda.is_available():
        raise RuntimeError('Multi-process DDP (WORLD_SIZE > 1) requires CUDA GPUs')
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    rank = int(os.environ.get('RANK', '0'))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl')
    return True, rank, local_rank, world_size


def broadcast_str(value: str, is_ddp: bool) -> str:
    if not is_ddp:
        return value
    box = [value]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def fmt(results):
    return ' | '.join(f"{k}: srcc {m['srcc']:.4f} plcc {m['plcc']:.4f}" for k, m in results.items())


def main():
    args = get_args()
    is_ddp, rank, local_rank, world_size = setup_distributed()
    is_main = (rank == 0)

    try:
        set_seed(args.seed)
        save_dir = os.path.join(args.checkpoints_dir, args.name)
        if is_main:
            util.mkdirs(save_dir)
            with open(os.path.join(save_dir, 'args.json'), 'w') as f:
                json.dump(vars(args), f, indent=2)

        # Rank 0 prepares split JSONs/downloads before other ranks read them.
        if is_main:
            data = build_loaders(args, rank=rank, world_size=world_size, verbose=True)
        if is_ddp:
            dist.barrier()
        if not is_main:
            data = build_loaders(args, rank=rank, world_size=world_size, verbose=False)

        if is_main:
            with open(os.path.join(save_dir, 'score_norm.json'), 'w') as f:
                json.dump(data['norms'], f, indent=2)

        gpu_ids = [local_rank] if torch.cuda.is_available() else []
        use_amp = (not args.no_amp) and torch.cuda.is_available()
        # the legacy Trainer reads these fields from an options object
        opt = SimpleNamespace(
            name=args.name, checkpoints_dir=args.checkpoints_dir, gpu_ids=gpu_ids,
            arch=args.arch, select_k=args.select_k, layer_range=(args.layer_start, args.layer_end),
            head_dim=args.head_dim, ffn_dim=args.ffn_dim,
            origin_mode=args.origin_mode, delta_mode=args.delta_mode,
            fix_backbone=True, optim=args.optim, lr=args.lr, beta1=args.beta1,
            weight_decay=args.weight_decay, loss=args.loss, save_trainable_only=True,
            ddp=is_ddp, amp=use_amp)
        trainer = Trainer(opt)
        if is_ddp:
            set_seed(args.seed + rank)
        device = trainer.device
        writer = SummaryWriter(os.path.join(save_dir, 'tb')) if is_main else None
        if is_main:
            n_trainable = sum(p.numel() for p in trainer.raw_model.parameters() if p.requires_grad)
            print(f"[model] trainable parameters: {n_trainable / 1e6:.2f}M "
                  f"(head_dim={args.head_dim}, ffn_dim={args.ffn_dim}, "
                  f"origin_mode={args.origin_mode}, delta_mode={args.delta_mode})")
            if is_ddp:
                print(f"[ddp] world_size={world_size}, per_gpu_batch_size={args.batch_size}, "
                      f"global_batch_size={args.batch_size * world_size}")
            print(f"[amp] fp16 autocast={'enabled' if use_amp else 'disabled'}")

        best_srcc, bad_epochs, t0 = -float('inf'), 0, time.time()
        best_path = os.path.join(save_dir, 'best')
        n_batches = len(data['train'])

        for epoch in range(1, args.epochs + 1):
            if hasattr(data['train'].sampler, 'set_epoch'):
                data['train'].sampler.set_epoch(epoch)
            trainer.train()
            for i, batch in enumerate(data['train']):
                trainer.total_steps += 1
                trainer.set_input(batch)
                trainer.optimize_parameters()
                if is_main:
                    writer.add_scalar('train/loss', trainer.loss.item(), trainer.total_steps)
                    print(f"\r[epoch {epoch:02d}/{args.epochs} | batch {i + 1:04d}/{n_batches:04d} | {time.time() - t0:.0f}s] "
                          f"loss {trainer.loss.item():.4f}", end='')
            if is_main:
                print()

            val = evaluate(trainer.raw_model, data['val'], device, is_ddp=is_ddp, rank=rank, use_amp=use_amp)
            action = 'continue'
            if is_main:
                srcc, plcc = mean_of(val, 'srcc'), mean_of(val, 'plcc')
                writer.add_scalar('val/srcc', srcc, epoch)
                writer.add_scalar('val/plcc', plcc, epoch)
                print(f"(val @ epoch {epoch}) {fmt(val)}")

                if srcc > best_srcc + 1e-4:
                    best_srcc, bad_epochs = srcc, 0
                    trainer.save_networks('best')
                    print(f"  new best val SRCC {best_srcc:.4f} -> saved")
                else:
                    bad_epochs += 1
                    if bad_epochs >= args.patience:
                        action = (
                            'stop'
                            if any((pg['lr'] / 10.) < args.min_lr for pg in trainer.optimizer.param_groups)
                            else 'reload'
                        )
                        bad_epochs = 0

            action = broadcast_str(action, is_ddp)
            if action == 'stop':
                if is_main:
                    print('lr below min_lr, stopping.')
                break
            if action == 'reload':
                trainer.adjust_learning_rate(args.min_lr)
                trainer.load_networks(best_path)  # continue from the best weights at the lower lr
                if is_main:
                    print(f"  lr -> {trainer.optimizer.param_groups[0]['lr']:.1e}, reloaded best checkpoint")

        # final: best checkpoint on every test set
        if is_ddp:
            dist.barrier()
        trainer.load_networks(best_path)
        test = evaluate(trainer.raw_model, data['test'], device, is_ddp=is_ddp, rank=rank, use_amp=use_amp)
        if is_main:
            print('\n[test] ' + fmt(test))
            with open(os.path.join(save_dir, 'results.json'), 'w') as f:
                json.dump({'best_val_srcc': best_srcc, 'test': test}, f, indent=2)
            writer.close()
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
