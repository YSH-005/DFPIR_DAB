## train_3D_DFPIR.py  -  DFPIR-DAB training (3 degradations: noise / rain / haze)
## Extracted from notebooks/DFPIR_DAB_kaggle.ipynb (cell 3) with Kaggle paths
## replaced by command-line arguments. Training logic is unchanged.
##
## New vs original:
##   - Uses ChannelShuffle_skip_textguaid from updated net/model.py
##   - DFPIRv2Loss: L1 + type classification + strength regression
##   - Visual encoder trains jointly with CLIP supervision (dual mode)
##   - Severity targets fed per batch for strength loss (#3)
##   - All original CLI args preserved + 3 new ones

import os, sys, time, shutil, argparse
# fix windows console encoding so unicode chars don't crash
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8",
                                  errors="replace")

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.autograd import Variable
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from utils.dataset_utils import PromptTrainDataset, DenoiseTestDataset, DerainDehazeDataset
from net.model import ChannelShuffle_skip_textguaid
import subprocess
from torch.utils.data import DataLoader
from utils.val_utils import AverageMeter, compute_psnr_ssim
from utils.image_io import save_image_tensor
import clip

# ══════════════════════════════════════════════════════════════════
# ARGS  (all original args kept + 3 new)
# ══════════════════════════════════════════════════════════════════

parser = argparse.ArgumentParser(description='Train DFPIR-DAB (3D)')
parser.add_argument('--data_root', type=str, default=None,
                    help='folder containing Train/ and test/ of the Kaggle '
                         'dataset. If given, fills all *_dir / *_path args.')

# original args
parser.add_argument('--save_epoch',  type=int,   default=1)
parser.add_argument('--save_item',   type=int,   default=2000)
parser.add_argument('--init_epoch',  type=int,   default=1)
parser.add_argument('--save_dir',    type=str,   default='checkpoints/')
parser.add_argument('--gpu',         type=str,   default="0")
parser.add_argument('--cuda',        type=int,   default=1)
parser.add_argument('--pretrained_1',type=str,   default='pretrained/DFPIR-3D.pth.tar',
                    help='original DFPIR 3D weights to fine-tune from')
parser.add_argument('--epochs',      type=int,   default=15)
parser.add_argument('--batch_size',  type=int,   default=2)
parser.add_argument('--lr',          type=float, default=1e-4)
parser.add_argument('--de_type',     nargs='+',
                    default=['denoise_15','denoise_25','denoise_50',
                             'derain','dehaze'])
parser.add_argument('--patch_size',  type=int,   default=64)
parser.add_argument('--num_workers', type=int,   default=8)
parser.add_argument('--data_file_dir',   type=str, default='data_dir/')
parser.add_argument('--denoise_dir',     type=str,
                    default='data_dir/train/Denoise/')
parser.add_argument('--derain_dir',      type=str,
                    default='data_dir/train/Derain/')
parser.add_argument('--dehaze_dir',      type=str,
                    default='data_dir/train/Dehaze/')
parser.add_argument('--wblogger',        type=str, default='promptir')
parser.add_argument('--denoise_path',    type=str,
                    default='data_dir/test/denoise/bsd68/')
parser.add_argument('--derain_path',     type=str,
                    default='data_dir/test/derain/Rain100L/')
parser.add_argument('--dehaze_path',     type=str,
                    default='data_dir/test/dehaze/SOTS/')
parser.add_argument('--output_path',     type=str,
                    default='output/train_eval/')

# ── NEW args for v2 improvements ──────────────────────────────────
parser.add_argument('--lambda_type',     type=float, default=0.1,
                    help='[NEW #3] weight for degradation type CE loss')
parser.add_argument('--lambda_strength', type=float, default=0.05,
                    help='[NEW #3] weight for severity regression loss')
parser.add_argument('--train_mode',      type=str,   default='dual',
                    choices=['dual','visual'],
                    help='[NEW #2] dual=CLIP+visual encoder, visual=encoder only')

args = parser.parse_args()

if args.data_root:
    _r = args.data_root
    args.denoise_dir  = os.path.join(_r, 'Train', 'Denoise') + '/'
    args.derain_dir   = os.path.join(_r, 'Train', 'Derain') + '/'
    args.dehaze_dir   = os.path.join(_r, 'Train', 'Dehaze') + '/'
    args.denoise_path = os.path.join(_r, 'test', 'denoise') + '/'
    args.derain_path  = os.path.join(_r, 'test', 'derain', 'Rain100L') + '/'
    args.dehaze_path  = os.path.join(_r, 'test', 'dehaze') + '/'

# ══════════════════════════════════════════════════════════════════
# SEVERITY TARGETS  (for improvement #3)
# de_id → normalised severity in [0,1]
# ══════════════════════════════════════════════════════════════════
SEVERITY_TARGETS = {0: 15/50, 1: 25/50, 2: 50/50, 3: 1.0, 4: 1.0}
psnr_max = 10

# ── device resolved once here, used everywhere ────────────────────
# always cuda:0 after CUDA_VISIBLE_DEVICES filters to the right card
_clip_device  = "cuda:0" if torch.cuda.is_available() else "cpu"
_train_device = _clip_device
print(f"Device: {_train_device}  "
      f"({'GPU: '+torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

# ══════════════════════════════════════════════════════════════════
# CLIP  (frozen — loaded once at module level)
# ══════════════════════════════════════════════════════════════════
clip_model, _ = clip.load("ViT-B/32", device=_clip_device)
for param in clip_model.parameters():
    param.requires_grad = False

inputext = [
    "Gaussian noise with a standard deviation of 15",
    "Gaussian noise with a standard deviation of 25",
    "Gaussian noise with a standard deviation of 50",
    "Rain degradation with rain lines",
    "Hazy degradation with normal haze",
]

# ══════════════════════════════════════════════════════════════════
# LOSS  (v2 — combines L1 + type CE + strength MSE)
# ══════════════════════════════════════════════════════════════════

class DFPIRv2Loss(nn.Module):
    def __init__(self, lambda_type=0.1, lambda_strength=0.05):
        super().__init__()
        self.l1       = nn.L1Loss()
        self.ce       = nn.CrossEntropyLoss()
        self.mse      = nn.MSELoss()
        self.lam_type = lambda_type
        self.lam_str  = lambda_strength

    def forward(self, restored, clean,
                type_logits=None, de_id=None,
                strength=None, sigma_norm=None):
        loss = self.l1(restored, clean)
        if type_logits is not None and de_id is not None:
            loss = loss + self.lam_type * self.ce(
                type_logits, de_id.to(restored.device))
        if strength is not None and sigma_norm is not None:
            loss = loss + self.lam_str * self.mse(
                strength.squeeze(1),
                sigma_norm.to(restored.device))
        return loss

# ══════════════════════════════════════════════════════════════════
# FOLDER STRUCTURE FIX
# DerainDehazeDataset expects input/ and target/ subfolders.
# Rain100L uses rain/ and norain/ — rename once if needed.
# ══════════════════════════════════════════════════════════════════

def _ensure_input_target(base, rain_name="rain", clean_name="norain"):
    """Rename rain→input, norain→target if input/ doesn't exist yet."""
    inp = os.path.join(base, "input")
    tgt = os.path.join(base, "target")
    src_rain  = os.path.join(base, rain_name)
    src_clean = os.path.join(base, clean_name)
    if not os.path.isdir(inp) and os.path.isdir(src_rain):
        os.rename(src_rain,  inp)
    if not os.path.isdir(tgt) and os.path.isdir(src_clean):
        os.rename(src_clean, tgt)

def _ensure_sots_input_target(sots_base):
    """SOTS uses hazy/ and clear/ — rename to input/ and target/."""
    _ensure_input_target(sots_base, rain_name="hazy", clean_name="clear")

# fix Rain100L
rain100l_base = args.derain_path
if not rain100l_base.endswith("Rain100L/") and \
   not rain100l_base.endswith("Rain100L"):
    rain100l_base = os.path.join(args.derain_path, "Rain100L")
_ensure_input_target(rain100l_base)
args.derain_path = rain100l_base.rstrip("/") + "/"

# fix SOTS
_ensure_sots_input_target(args.dehaze_path)

# ── also fix target filenames for derain if needed ────────────────
# DerainDehazeDataset._get_gt_path does replace("input/", "target/no")
# so target files must be named norain-001.png etc.
# if they are named 1.png, 2.png — add the norain- prefix
def _fix_target_filenames(target_dir):
    if not os.path.isdir(target_dir):
        return
    files = os.listdir(target_dir)
    for f in files:
        if not f.startswith("norain-") and f.endswith(".png"):
            src = os.path.join(target_dir, f)
            dst = os.path.join(target_dir, "norain-" + f)
            if not os.path.exists(dst):
                os.rename(src, dst)

_fix_target_filenames(os.path.join(rain100l_base, "target"))

# ══════════════════════════════════════════════════════════════════
# TEST DATASETS
# ══════════════════════════════════════════════════════════════════
denoise_splits = ["bsd68/"]
denoise_tests  = []
base_path      = args.denoise_path   # already points to test/denoise/

for i in denoise_splits:
    args.denoise_path = os.path.join(base_path, i)
    denoise_tests.append(DenoiseTestDataset(args))


# ══════════════════════════════════════════════════════════════════
# TRAIN
# ══════════════════════════════════════════════════════════════════

def train(train_loader, model, optimizer, epoch,
          epoch_total, criterion):
    losses = AverageMeter()
    writer = SummaryWriter("./logs_train")
    psnr_tqdm = 10
    ssim_tqdm = 0.009
    loss_tqdm = 0.0
    loss_sum  = 0.0

    model.train()
    global psnr_max

    loop = tqdm(train_loader, total=len(train_loader),
                leave=False, colour="magenta")

    for i, ([clean_name, de_id], degrad_patch, clean_patch) in enumerate(loop):

        input_var  = Variable(degrad_patch.to(_train_device))
        target_var = Variable(clean_patch.to(_train_device))
        de_id_t    = de_id  # keep on CPU for indexing

        # ── build CLIP text code ──────────────────────────────────
        img_ids           = de_id.tolist()
        text_prompt_list  = [inputext[idx] for idx in img_ids]
        text_token        = clip.tokenize(text_prompt_list).to(_clip_device)
        text_code         = clip_model.encode_text(text_token).to(
                                dtype=torch.float32)

        # ── severity targets for strength loss (#3) ───────────────
        sev = torch.tensor(
            [SEVERITY_TARGETS[int(x)] for x in img_ids],
            dtype=torch.float32)

        # ── forward ───────────────────────────────────────────────
        if args.train_mode == 'dual':
            # pass CLIP text code, but also run visual encoder for aux loss
            # [Change 5] Visual Degradation Encoder + CodeFusion
            v_code, type_log, strength = model.visual_encoder(input_var)
            output = model(input_var, text_code=text_code)
        else:
            # visual-only mode — no CLIP supervision
            output, type_log, strength, _ = model.forward_with_aux(input_var)

        loss = criterion(output, target_var,
                         type_logits=type_log,
                         de_id=de_id_t,
                         strength=strength,
                         sigma_norm=sev)

        loss_sum += loss.item()
        losses.update(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (i % 10 == 0) and (i != 0):
            loss_tqdm = loss_sum / 10
            loss_sum  = 0.0
            writer.add_scalar("train_loss", loss.item(), i)

        if (i % args.save_item == 0) and (i != 0):
            (psnr_n15, ssim_n15, psnr_n25, ssim_n25,
             psnr_n50, ssim_n50, psnr_rain, ssim_rain,
             psnr_haze, ssim_haze) = test(model, criterion)
            psnr_avr  = (psnr_n15+psnr_n25+psnr_n50+psnr_rain+psnr_haze)/5
            ssim_avr  = (ssim_n15+ssim_n25+ssim_n50+ssim_rain+ssim_haze)/5
            psnr_tqdm = psnr_avr
            ssim_tqdm = ssim_avr

            ckpt = {
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
            }
            if psnr_avr > psnr_max - 0.0001:
                psnr_max = max(psnr_avr, psnr_max)
                torch.save(ckpt, os.path.join(
                    args.save_dir,
                    f'ckpt_v2_{epoch:04d}_{i//args.save_item}'
                    f'_n{psnr_n15:.2f}-{ssim_n15:.4f}'
                    f'_{psnr_n25:.2f}-{ssim_n25:.4f}'
                    f'_{psnr_n50:.2f}-{ssim_n50:.4f}'
                    f'_r{psnr_rain:.2f}-{ssim_rain:.4f}'
                    f'_h{psnr_haze:.2f}-{ssim_haze:.4f}'
                    f'_avr{psnr_avr:.2f}-{ssim_avr:.4f}.pth.tar'))
            else:
                torch.save({}, os.path.join(
                    args.save_dir,
                    f'ckpt_v2_{epoch:04d}_{i//args.save_item}'
                    f'_n{psnr_n15:.2f}-{psnr_n25:.2f}-{psnr_n50:.2f}'
                    f'_r{psnr_rain:.2f}_h{psnr_haze:.2f}'
                    f'_avr{psnr_avr:.2f}.pth.tar'))

        loop.set_description(
            f'Epoch:[{epoch}/{args.epochs}] item:[{i}/{len(train_loader)}]')
        loop.set_postfix(loss=loss_tqdm,
                         psnr=f'{psnr_tqdm:.4f}',
                         ssim=f'{ssim_tqdm:.4f}')

    writer.close()
    return losses.avg


# ══════════════════════════════════════════════════════════════════
# TEST  (unchanged logic from original)
# ══════════════════════════════════════════════════════════════════

def test(model, criterion):
    model.eval()
    for testset, name in zip(denoise_tests, denoise_splits):
        psnr_g15, ssim_g15 = test_Denoise(model, testset, sigma=15,
                                           text_prompt=inputext[0])
        psnr_g25, ssim_g25 = test_Denoise(model, testset, sigma=25,
                                           text_prompt=inputext[1])
        psnr_g50, ssim_g50 = test_Denoise(model, testset, sigma=50,
                                           text_prompt=inputext[2])

    derain_set = DerainDehazeDataset(args, addnoise=False, sigma=15)
    psnr_rain, ssim_rain = test_Derain_Dehaze(model, derain_set,
                                               task="derain",
                                               text_prompt=inputext[3])
    psnr_haze, ssim_haze = test_Derain_Dehaze(model, derain_set,
                                               task="dehaze",
                                               text_prompt=inputext[4])
    return (psnr_g15, ssim_g15, psnr_g25, ssim_g25,
            psnr_g50, ssim_g50, psnr_rain, ssim_rain,
            psnr_haze, ssim_haze)


def _pad_to_8(x):
    """Pad H,W to multiple of 8 (needed by PixelUnshuffle)."""
    _, _, h, w = x.shape
    ph = (8 - h % 8) % 8
    pw = (8 - w % 8) % 8
    return F.pad(x, (0, pw, 0, ph), mode='reflect'), h, w


def test_Denoise(net, dataset, sigma=15, text_prompt=""):
    output_path = os.path.join(args.output_path, 'denoise', str(sigma)) + '/'
    os.makedirs(output_path, exist_ok=True)
    dataset.set_sigma(sigma)
    testloader = DataLoader(dataset, batch_size=1, pin_memory=True,
                            shuffle=False, num_workers=0)
    psnr = AverageMeter(); ssim = AverageMeter()
    text_token = clip.tokenize(text_prompt).to(_clip_device)
    text_code  = clip_model.encode_text(text_token).to(dtype=torch.float32)
    with torch.no_grad():
        for ([clean_name], degrad_patch, clean_patch) in tqdm(testloader,
                                                               colour="cyan"):
            degrad_patch = degrad_patch.to(_clip_device)
            clean_patch  = clean_patch.to(_clip_device)
            pad, h, w = _pad_to_8(degrad_patch)
            restored = net(pad, text_code)[:, :, :h, :w]
            t_psnr, t_ssim, N = compute_psnr_ssim(restored, clean_patch)
            psnr.update(t_psnr, N); ssim.update(t_ssim, N)
            save_image_tensor(restored,
                              output_path + clean_name[0] +
                              f'_{t_psnr:.2f}.png')
    print(f"Denoise sigma={sigma}: psnr={psnr.avg:.2f} ssim={ssim.avg:.4f}")
    return psnr.avg, ssim.avg


def test_Derain_Dehaze(net, dataset, task="derain", text_prompt=""):
    output_path = os.path.join(args.output_path, task) + '/'
    os.makedirs(output_path, exist_ok=True)
    dataset.set_dataset(task)
    testloader = DataLoader(dataset, batch_size=1, pin_memory=True,
                            shuffle=False, num_workers=0)
    psnr = AverageMeter(); ssim = AverageMeter()
    text_token = clip.tokenize(text_prompt).to(_clip_device)
    text_code  = clip_model.encode_text(text_token).to(dtype=torch.float32)
    with torch.no_grad():
        for ([deg_name], degrad_patch, clean_patch) in tqdm(testloader,
                                                             colour="cyan"):
            degrad_patch = degrad_patch.to(_clip_device)
            clean_patch  = clean_patch.to(_clip_device)
            pad, h, w = _pad_to_8(degrad_patch)
            restored = net(pad, text_code)[:, :, :h, :w]
            # handle size mismatch between hazy and clear (SOTS)
            _, _, ch, cw = clean_patch.shape
            restored = restored[:, :, :ch, :cw]
            t_psnr, t_ssim, N = compute_psnr_ssim(restored, clean_patch)
            psnr.update(t_psnr, N); ssim.update(t_ssim, N)
            save_image_tensor(restored,
                              output_path + deg_name[0] +
                              f'_{t_psnr:.2f}.png')
    print(f"{task}: psnr={psnr.avg:.2f} ssim={ssim.avg:.4f}")
    return psnr.avg, ssim.avg


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    os.environ["CUDA_DEVICE_ORDER"]    = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    np.random.seed(0); torch.manual_seed(0)

    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        torch.backends.cudnn.benchmark = True

    # _train_device already set at module level as cuda:0 or cpu
    print(f"Training device : {_train_device}")

    model     = ChannelShuffle_skip_textguaid(device=_train_device)
    criterion = DFPIRv2Loss(lambda_type=args.lambda_type,
                             lambda_strength=args.lambda_strength)
    model.to(_train_device)

    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model v2 — {params:.2f}M params")
    print(f"  train_mode     : {args.train_mode}")
    print(f"  lambda_type    : {args.lambda_type}")
    print(f"  lambda_strength: {args.lambda_strength}")

    # ── load checkpoint ───────────────────────────────────────────
    ckpt_path = os.path.join(
        args.save_dir,
        f'checkpoint_{args.init_epoch:04d}.pth.tar')

    if os.path.exists(ckpt_path):
        info = torch.load(ckpt_path)
        print(f'Resuming from {ckpt_path}')
        model.load_state_dict(info['state_dict'])
        optimizer = torch.optim.Adam(model.parameters())
        optimizer.load_state_dict(info['optimizer'])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs)
        scheduler.load_state_dict(info['scheduler'])
        cur_epoch = info['epoch']
    else:
        os.makedirs(args.save_dir, exist_ok=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs)
        cur_epoch = args.init_epoch

    # ── load pretrained v1 weights (finetune) ─────────────────────
    if args.pretrained_1 and os.path.isfile(args.pretrained_1):
        print(f"Loading pretrained: {args.pretrained_1}")
        pre    = torch.load(args.pretrained_1,
                            map_location=torch.device(_train_device))
        p_dict = pre.get('state_dict', pre)
        m_dict = model.state_dict()
        p_dict = {k: v for k, v in p_dict.items()
                  if k in m_dict and m_dict[k].shape == v.shape}
        m_dict.update(p_dict)
        model.load_state_dict(m_dict)
        print(f"  Loaded {len(p_dict)} matching tensors from v1")
    else:
        print("No pretrained_1 found — training from scratch")

    # ── data ──────────────────────────────────────────────────────
    train_dataset = PromptTrainDataset(args)
    train_loader  = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers,
        pin_memory=True, drop_last=True)

    print(f"\nDataset loaded — {len(train_dataset)} samples")
    print(f"Steps/epoch: {len(train_loader)}")

    # ── initial test ──────────────────────────────────────────────
    (psnr_n15,ssim_n15,psnr_n25,ssim_n25,
     psnr_n50,ssim_n50,psnr_rain,ssim_rain,
     psnr_haze,ssim_haze) = test(model, criterion)
    psnr_avr = (psnr_n15+psnr_n25+psnr_n50+psnr_rain+psnr_haze)/5
    ssim_avr = (ssim_n15+ssim_n25+ssim_n50+ssim_rain+ssim_haze)/5
    print(f"Initial  avr_psnr={psnr_avr:.4f}  avr_ssim={ssim_avr:.4f}")

    # ── training loop ─────────────────────────────────────────────
    for epoch in range(cur_epoch, args.epochs + 1):
        loss = train(train_loader, model, optimizer,
                     epoch, args.epochs + 1, criterion)
        scheduler.step()

        if epoch % args.save_epoch == 0:
            (psnr_n15,ssim_n15,psnr_n25,ssim_n25,
             psnr_n50,ssim_n50,psnr_rain,ssim_rain,
             psnr_haze,ssim_haze) = test(model, criterion)
            psnr_avr = (psnr_n15+psnr_n25+psnr_n50+psnr_rain+psnr_haze)/5
            ssim_avr = (ssim_n15+ssim_n25+ssim_n50+ssim_rain+ssim_haze)/5

            ckpt = {
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
            }
            if psnr_avr > psnr_max - 0.01:
                psnr_max = max(psnr_avr, psnr_max)
                torch.save(ckpt, os.path.join(
                    args.save_dir,
                    f'ckpt_v2_{epoch:04d}'
                    f'_n{psnr_n15:.2f}-{ssim_n15:.4f}'
                    f'_{psnr_n25:.2f}-{ssim_n25:.4f}'
                    f'_{psnr_n50:.2f}-{ssim_n50:.4f}'
                    f'_r{psnr_rain:.2f}-{ssim_rain:.4f}'
                    f'_h{psnr_haze:.2f}-{ssim_haze:.4f}'
                    f'_avr{psnr_avr:.2f}-{ssim_avr:.4f}.pth.tar'))
            else:
                torch.save({}, os.path.join(
                    args.save_dir,
                    f'ckpt_v2_{epoch:04d}'
                    f'_n{psnr_n15:.2f}-{psnr_n25:.2f}-{psnr_n50:.2f}'
                    f'_r{psnr_rain:.2f}_h{psnr_haze:.2f}'
                    f'_avr{psnr_avr:.2f}.pth.tar'))

        print(f"Epoch [{epoch}]  lr={optimizer.param_groups[-1]['lr']:.6f}"
              f"  loss={loss:.5f}")