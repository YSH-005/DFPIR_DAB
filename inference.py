"""
inference.py - restore your own images with a DFPIR-DAB checkpoint.

No ground truth is needed. Pick the degradation type so the matching CLIP
text prompt is used (the same prompts as in training).

Example
    python inference.py --ckpt checkpoints/<ckpt>.pth.tar \
        --input path/to/hazy_images --task dehaze --output output/my_results
    python inference.py --ckpt checkpoints/<ckpt>.pth.tar \
        --input noisy.png --task denoise_25 --output output/my_results
"""
import argparse
import os

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import ToTensor

import clip
from test_3D_DFPIR import INPUT_TEXT, load_model, pad_to_8
from utils.image_io import save_image_tensor

TASKS = ['denoise_15', 'denoise_25', 'denoise_50', 'derain', 'dehaze']
IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def main():
    p = argparse.ArgumentParser(description='DFPIR-DAB inference on arbitrary images')
    p.add_argument('--ckpt', required=True)
    p.add_argument('--input', required=True, help='an image file or a folder of images')
    p.add_argument('--task', required=True, choices=TASKS,
                   help='degradation type (selects the CLIP text prompt)')
    p.add_argument('--output', default='output/inference/')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    if os.path.isdir(args.input):
        files = sorted(os.path.join(args.input, f) for f in os.listdir(args.input)
                       if f.lower().endswith(IMG_EXTS))
    else:
        files = [args.input]
    os.makedirs(args.output, exist_ok=True)

    clip_model, _ = clip.load("ViT-B/32", device=args.device)
    model = load_model(args.ckpt, args.device)
    with torch.no_grad():
        tok = clip.tokenize(INPUT_TEXT[TASKS.index(args.task)]).to(args.device)
        code = clip_model.encode_text(tok).to(dtype=torch.float32)
        to_tensor = ToTensor()
        for f in files:
            img = np.array(Image.open(f).convert('RGB'))
            x = to_tensor(img).unsqueeze(0).to(args.device)
            pad, h, w = pad_to_8(x)
            out = model(pad, code)[:, :, :h, :w].clamp(0, 1)
            name = os.path.splitext(os.path.basename(f))[0]
            save_image_tensor(out, os.path.join(args.output, name + '_restored.png'))
            print(f"{f} -> {name}_restored.png")


if __name__ == '__main__':
    main()
