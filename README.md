# DFPIR-DAB: Degradation-Aware Feature Perturbation for All-in-One Image Restoration with Dynamic Attention and Blind Inference

Nayan Jindal, Piyush Sharma, Shubham Kumar Didharia, Dr. Surendra Nagar, Rohit Kumar Ahlawat
Department of Computer Science and Engineering, Netaji Subhas University of Technology (NSUT), New Delhi

This repository contains the code, training script, evaluation script and trained checkpoint for **DFPIR-DAB**, an extension of [DFPIR (CVPR 2025)](https://github.com/TxpHome/DFPIR) for all-in-one image restoration on **three degradations**: Gaussian denoising (σ = 15, 25, 50), deraining and dehazing.

![Architecture](./Architecture/Architecture.png)

---

## 1. What DFPIR-DAB changes

DFPIR-DAB keeps the DFPIR backbone (Restormer encoder–decoder with Degradation-Guided Perturbation Blocks at the skip connections) and adds the following, all in [`net/model.py`](net/model.py):

| # | Change | Where in `net/model.py` |
|---|--------|-------------------------|
| 1 | Per-channel learnable output scale γ (replaces the fixed 0.2) | `Topm_CrossAttention_Restormer.gamma` |
| 2 | Learnable per-head top-k sparsity ratio (vectorised, gradient-safe) | `Topm_CrossAttention_Restormer.k_logit`, `_topk_attn` |
| 3 | Degradation-conditioned k-offset (tanh, zero-init) | `Topm_CrossAttention_Restormer.k_cond` |
| 4 | Severity-gated skip-connection blending | `ChannelShuffle_skip_textguaid._blend` |
| 5 | Visual Degradation Encoder + CodeFusion gate (blind inference path) | `VisualDegradationEncoder`, `CodeFusion` |
| 6 | Frequency-domain (FFT) branch inside the VDE | `FrequencyBranch` |
| 7 | Supervised contrastive loss helper | `supervised_contrastive_loss` |
| 8 | Window-attention fallback for very large feature maps (off by default) | `Topm_CrossAttention_Restormer._window_attn` |

Training ([`train_3D_DFPIR.py`](train_3D_DFPIR.py)) fine-tunes the original DFPIR 3-degradation weights with L1 + degradation-type cross-entropy + severity regression (`DFPIRv2Loss`).

---

## 2. Repository layout

```
DFPIR_DAB/
├── net/model.py              # DFPIR-DAB network (ChannelShuffle_skip_textguaid)
├── utils/
│   ├── dataset_utils.py      # train / test datasets (3 degradations)
│   ├── degradation_utils.py  # on-the-fly Gaussian noise for denoising
│   ├── image_utils.py        # crop / augmentation helpers
│   ├── image_io.py           # image saving
│   └── val_utils.py          # PSNR / SSIM
├── data_dir/                 # training lists (written by prepare_data.py)
├── prepare_data.py           # step 3: data cleanup + training lists
├── train_3D_DFPIR.py         # step 4: training
├── test_3D_DFPIR.py          # step 5: evaluation with a checkpoint
├── inference.py              # restore your own images
├── notebooks/DFPIR_DAB_kaggle.ipynb   # original Kaggle run (with full training log)
├── Architecture/Architecture.png
└── requirements.txt
```

---

## 3. End-to-end steps

### Step 1. Environment

Python 3.10 or 3.11 and an NVIDIA GPU are recommended (the model also runs on CPU for evaluation, slowly).

```bash
git clone https://github.com/YSH-005/DFPIR_DAB.git
cd DFPIR_DAB

conda create -n dfpir_dab python=3.10 -y
conda activate dfpir_dab

# install PyTorch for your CUDA version first, see https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

On the first run, CLIP downloads its ViT-B/32 weights (about 340 MB) automatically.

### Step 2. Download the dataset

We follow the evaluation protocol established in prior all-in-one restoration work. For denoising, training is conducted on BSD400 and WED (Waterloo Exploration Database) images, with evaluation on CBSD68 at noise levels σ ∈ {15, 25, 50}. Dehazing experiments use the SOTS benchmark and deraining uses Rain100L. In the all-in-one setting, a single unified model is trained jointly on the combined training sets and assessed across all tasks simultaneously.

All training and test data used in this work is packaged in our Kaggle dataset: **https://www.kaggle.com/datasets/psh2005/dfpir-ds**. The same data was used to evaluate both the DFPIR baseline and DFPIR-DAB.

Download it with the Kaggle CLI (needs a Kaggle API token in `~/.kaggle/kaggle.json`) or from the web page:

```bash
pip install kaggle
kaggle datasets download -d psh2005/dfpir-ds -p data_raw --unzip
```

After unzipping, the layout is:

```
data_raw/
└── data/data/                  # <-- this folder is DATA_ROOT below
    ├── Train/
    │   ├── Denoise/            # 800 clean images (noise is added on the fly)
    │   ├── Derain/rainy/       # rain-*.png
    │   ├── Derain/gt/          # norain-*.png
    │   ├── Dehaze/synthetic/   # *_hazy.png
    │   └── Dehaze/original/    # clean images
    └── test/
        ├── denoise/bsd68/
        ├── derain/Rain100L/{input,target}/
        └── dehaze/{input,target}/
```

Set a shell variable for convenience:

```bash
DATA_ROOT=data_raw/data/data
```

If you download the zip from the web page instead, unzip it into `data_raw/` so that `data_raw/data/data/Train` exists.

### Step 3. Prepare the data

```bash
python prepare_data.py --data_root $DATA_ROOT
```

This normalises a few file names and writes the training lists `data_dir/noisy/denoise.txt`, `data_dir/rainy/rainTrain.txt` and `data_dir/hazy/hazy_outside.txt`.

### Step 4. Train (optional, to reproduce the checkpoint)

Training starts from the original DFPIR 3-degradation weights. Download `DFPIR-3D.pth.tar` from [Google Drive](https://drive.google.com/file/d/1DXRRUeD8S-PuQRM6Z1DgOzSkXW1Wm4RE/view?usp=sharing) and place it in a `pretrained/` folder in the repository root, so the path is `pretrained/DFPIR-3D.pth.tar`.

```bash
python train_3D_DFPIR.py \
    --data_root $DATA_ROOT \
    --pretrained_1 pretrained/DFPIR-3D.pth.tar \
    --save_dir checkpoints/ \
    --epochs 15 --batch_size 2 --patch_size 64 --lr 1e-4 \
    --gpu 0
```

These are the default values and the settings used for the released checkpoint (Adam, cosine LR schedule, L1 + 0.1·type CE + 0.05·severity MSE, `--train_mode dual`). After every epoch the script evaluates on the test split and saves a checkpoint named

```
checkpoints/ckpt_v2_<epoch>_n<σ15 PSNR-SSIM>_<σ25>_<σ50>_r<rain>_h<haze>_avr<avg PSNR-SSIM>.pth.tar
```

so the scores are visible in the file name. On Windows, add `--num_workers 0` if the DataLoader hangs. The full log of our run is in `notebooks/DFPIR_DAB_kaggle.ipynb`.

### Step 5. Evaluate with the trained checkpoint

**Download the checkpoint** `ckpt_v2_0014_n34.44-0.9336_31.87-0.8917_28.59-0.8006_r38.72-0.9845_h39.52-0.9928_avr34.63-0.9206.pth.tar` from [this Google Drive folder](https://drive.google.com/drive/folders/1xRqdLT4wKkFVy02hmFkqHfDipkVMAMqd?usp=sharing).

Create a `checkpoints/` folder in the repository root, put the downloaded file in it, and run:

```bash
python test_3D_DFPIR.py \
    --ckpt checkpoints/ckpt_v2_0014_n34.44-0.9336_31.87-0.8917_28.59-0.8006_r38.72-0.9845_h39.52-0.9928_avr34.63-0.9206.pth.tar \
    --data_root $DATA_ROOT \
    --output_path output/test/
```

How the checkpoint produces the results:

1. `test_3D_DFPIR.py` builds `ChannelShuffle_skip_textguaid` and loads the checkpoint's `state_dict` (all 635 tensors, including the new DFPIR-DAB parameters).
2. For each task, the matching text prompt (e.g. `"Hazy degradation with normal haze"`) is encoded with frozen CLIP ViT-B/32 into a 512-d degradation code.
3. Each degraded test image is padded to a multiple of 8, passed through the network together with that code, and cropped back to its original size.
4. The restored image is saved and compared with the ground truth for PSNR / SSIM.

Outputs:

```
output/test/denoise/15/<name>_<psnr>.png
output/test/denoise/25/<name>_<psnr>.png
output/test/denoise/50/<name>_<psnr>.png
output/test/derain/<name>_<psnr>.png
output/test/dehaze/<name>_<psnr>.png
```

and a summary printed to the console, ending with the 5-setting average. The numbers in the checkpoint file name were measured during training; denoising adds random Gaussian noise at test time, so a re-run can differ slightly in the second decimal. Use `--tasks dehaze` (or `denoise`, `derain`) to run a single task and `--device cpu` if no GPU is available.

### Step 6. Restore your own images (optional)

```bash
python inference.py --ckpt checkpoints/<checkpoint>.pth.tar \
    --input path/to/images_or_single_image --task dehaze --output output/my_results
```

`--task` is one of `denoise_15`, `denoise_25`, `denoise_50`, `derain`, `dehaze` and selects the CLIP prompt.

---

## 4. Results

PSNR (dB) / SSIM on the three-task benchmark, as reported in the paper (Table 1):

| Method | Dehaze | Derain | Denoise σ15 | Denoise σ25 | Denoise σ50 | Avg |
|--------|--------|--------|-------------|-------------|-------------|-----|
| DFPIR  | 29.51 / .962 | 38.94 / .984 | 34.49 / .935 | 31.92 / .894 | 28.67 / .807 | 32.70 / .916 |
| **DFPIR-DAB (ours)** | **39.53 / .9933** | 38.69 / .9845 | 34.46 / .9343 | 31.88 / .8922 | 28.59 / .8008 | **34.63 / .9210** |

Scores recorded for the released checkpoint during training (from its file name): dehaze 39.52 / .9928, derain 38.72 / .9845, σ15 34.44 / .9336, σ25 31.87 / .8917, σ50 28.59 / .8006, average 34.63 / .9206.

---

## 5. Acknowledgements

This work builds directly on **DFPIR** by Xiangpeng Tian, Xiangyu Liao, Xiao Liu, Meng Li and Chao Ren ([code](https://github.com/TxpHome/DFPIR)), which in turn builds on [PromptIR](https://github.com/va1shn9v/PromptIR) and [PIP](https://github.com/longzilicart/pip_universal). The backbone, DGPB design, data pipeline and original 3D weights come from DFPIR. Please cite their work:

```bibtex
@inproceedings{tian2025degradation,
  title={Degradation-Aware Feature Perturbation for All-in-One Image Restoration},
  author={Tian, Xiangpeng and Liao, Xiangyu and Liu, Xiao and Li, Meng and Ren, Chao},
  booktitle={Proceedings of the Computer Vision and Pattern Recognition Conference},
  pages={28165--28175},
  year={2025}
}
```
