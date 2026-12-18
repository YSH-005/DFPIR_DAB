"""
test_3D_DFPIR.py - evaluate a DFPIR-DAB checkpoint on the 3 degradation tasks.

  * Denoising  (BSD68, Gaussian noise sigma = 15 / 25 / 50)
  * Deraining  (Rain100L)
  * Dehazing   (SOTS-style hazy / clear pairs)

For every test image the restored output is written to
    <output_path>/denoise/<sigma>/<name>_<psnr>.png
    <output_path>/derain/<name>_<psnr>.png
    <output_path>/dehaze/<name>_<psnr>.png
and PSNR / SSIM are printed per task plus the 5-way average used in the paper.

The evaluation code (padding to a multiple of 8, CLIP text prompts, metric
computation) is the same as the evaluation inside train_3D_DFPIR.py.

Example
    python test_3D_DFPIR.py \
        --ckpt checkpoints/ckpt_v2_0014_..._avr34.63-0.9206.pth.tar \
        --data_root /path/to/dfpir-ds/data/data \
        --output_path output/test/
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

import clip
from net.model import ChannelShuffle_skip_textguaid
from utils.dataset_utils import DenoiseTestDataset, DerainDehazeDataset
from utils.image_io import save_image_tensor
from utils.val_utils import AverageMeter, compute_psnr_ssim

# Same text prompts as used during training (index = degradation id)
INPUT_TEXT = [
    "Gaussian noise with a standard deviation of 15",
    "Gaussian noise with a standard deviation of 25",
    "Gaussian noise with a standard deviation of 50",
    "Rain degradation with rain lines",
    "Hazy degradation with normal haze",
]


def get_args():
    p = argparse.ArgumentParser(description='Test DFPIR-DAB (3D)')
    p.add_argument('--ckpt', type=str, required=True,
                   help='path to the DFPIR-DAB checkpoint (.pth.tar)')
    p.add_argument('--data_root', type=str, default=None,
                   help='folder containing test/ (e.g. .../dfpir-ds/data/data). '
                        'Fills --denoise_path/--derain_path/--dehaze_path.')
    p.add_argument('--denoise_path', type=str, default='data/test/denoise/',
                   help='folder that contains bsd68/')
    p.add_argument('--derain_path', type=str, default='data/test/derain/Rain100L/',
                   help='folder that contains input/ and target/')
    p.add_argument('--dehaze_path', type=str, default='data/test/dehaze/',
                   help='folder that contains input/ and target/')
    p.add_argument('--output_path', type=str, default='output/test/')
    p.add_argument('--tasks', nargs='+', default=['denoise', 'derain', 'dehaze'],
                   choices=['denoise', 'derain', 'dehaze'])
    p.add_argument('--device', type=str,
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=0,
                   help='seed for the synthetic Gaussian noise in denoising')
    args = p.parse_args()

    if args.data_root:
        args.denoise_path = os.path.join(args.data_root, 'test', 'denoise') + '/'
        args.derain_path = os.path.join(args.data_root, 'test', 'derain', 'Rain100L') + '/'
        args.dehaze_path = os.path.join(args.data_root, 'test', 'dehaze') + '/'
    for k in ('denoise_path', 'derain_path', 'dehaze_path', 'output_path'):
        v = getattr(args, k)
        if not v.endswith('/'):
            setattr(args, k, v + '/')
    return args


def load_model(ckpt_path, device):
    model = ChannelShuffle_skip_textguaid(device=device)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = ckpt.get('state_dict', ckpt)
    state = {k.replace('module.', '', 1) if k.startswith('module.') else k: v
             for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"WARNING: {len(missing)} model tensors not found in checkpoint, "
              f"e.g. {missing[:5]}")
    if unexpected:
        print(f"WARNING: {len(unexpected)} checkpoint tensors not used, "
              f"e.g. {unexpected[:5]}")
    if not missing and not unexpected:
        print(f"Loaded all {len(state)} tensors from {ckpt_path}")
    if 'epoch' in ckpt:
        print(f"Checkpoint epoch field: {ckpt['epoch']}")
    model.to(device).eval()
    return model


def pad_to_8(x):
    """Pad H, W to a multiple of 8 (needed by the down/up-sampling)."""
    _, _, h, w = x.shape
    ph = (8 - h % 8) % 8
    pw = (8 - w % 8) % 8
    return F.pad(x, (0, pw, 0, ph), mode='reflect'), h, w


class Evaluator:
    def __init__(self, model, clip_model, device, output_path):
        self.model = model
        self.clip_model = clip_model
        self.device = device
        self.output_path = output_path

    @torch.no_grad()
    def text_code(self, prompt):
        tok = clip.tokenize(prompt).to(self.device)
        return self.clip_model.encode_text(tok).to(dtype=torch.float32)

    @torch.no_grad()
    def run(self, loader, out_dir, prompt):
        os.makedirs(out_dir, exist_ok=True)
        code = self.text_code(prompt)
        psnr, ssim = AverageMeter(), AverageMeter()
        t0 = time.time()
        for ([name], degrad, clean) in tqdm(loader, leave=False):
            degrad = degrad.to(self.device)
            clean = clean.to(self.device)
            pad, h, w = pad_to_8(degrad)
            restored = self.model(pad, code)[:, :, :h, :w]
            _, _, ch, cw = clean.shape
            restored = restored[:, :, :ch, :cw]
            p, s, n = compute_psnr_ssim(restored, clean)
            psnr.update(p, n)
            ssim.update(s, n)
            save_image_tensor(restored, os.path.join(out_dir, f"{name[0]}_{p:.2f}.png"))
        dt = (time.time() - t0) / max(len(loader), 1)
        return psnr.avg, ssim.avg, dt


def main():
    args = get_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device
    print(f"Device: {device}")

    clip_model, _ = clip.load("ViT-B/32", device=device)
    clip_model.eval()
    model = load_model(args.ckpt, device)
    ev = Evaluator(model, clip_model, device, args.output_path)

    results = {}
    if 'denoise' in args.tasks:
        dargs = argparse.Namespace(denoise_path=os.path.join(args.denoise_path, 'bsd68') + '/')
        dset = DenoiseTestDataset(dargs)
        for i, sigma in enumerate([15, 25, 50]):
            dset.set_sigma(sigma)
            loader = DataLoader(dset, batch_size=1, shuffle=False, num_workers=0)
            p, s, dt = ev.run(loader, os.path.join(args.output_path, 'denoise', str(sigma)),
                              INPUT_TEXT[i])
            results[f'noise{sigma}'] = (p, s)
            print(f"BSD68  sigma={sigma}: PSNR {p:.2f}  SSIM {s:.4f}  ({dt*1000:.0f} ms/img)")

    rd_args = argparse.Namespace(derain_path=args.derain_path, dehaze_path=args.dehaze_path)
    if 'derain' in args.tasks:
        dset = DerainDehazeDataset(rd_args, task='derain')
        loader = DataLoader(dset, batch_size=1, shuffle=False, num_workers=0)
        p, s, dt = ev.run(loader, os.path.join(args.output_path, 'derain'), INPUT_TEXT[3])
        results['rain'] = (p, s)
        print(f"Rain100L       : PSNR {p:.2f}  SSIM {s:.4f}  ({dt*1000:.0f} ms/img)")
    if 'dehaze' in args.tasks:
        dset = DerainDehazeDataset(rd_args, task='dehaze')
        loader = DataLoader(dset, batch_size=1, shuffle=False, num_workers=0)
        p, s, dt = ev.run(loader, os.path.join(args.output_path, 'dehaze'), INPUT_TEXT[4])
        results['haze'] = (p, s)
        print(f"Dehaze         : PSNR {p:.2f}  SSIM {s:.4f}  ({dt*1000:.0f} ms/img)")

    if len(results) == 5:
        pa = sum(v[0] for v in results.values()) / 5
        sa = sum(v[1] for v in results.values()) / 5
        print("-" * 60)
        print(f"Average (5 settings): PSNR {pa:.2f}  SSIM {sa:.4f}")
    print(f"Restored images written to {args.output_path}")


if __name__ == '__main__':
    main()
