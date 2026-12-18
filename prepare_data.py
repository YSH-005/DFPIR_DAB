"""
prepare_data.py - one-time data preparation for DFPIR-DAB (3 degradations).

This is the "data cleanup & txt list generation" step from the Kaggle notebook
(notebooks/DFPIR_DAB_kaggle.ipynb, cell 2), turned into a script with CLI args.

It
  1. removes stray .ipynb_checkpoints folders,
  2. normalises a few file names (wed_XXXX -> wedXXXX, .jpg -> .png for haze GT,
     rain-NNN / norain-NNN numbering for Rain100L),
  3. writes the training lists the dataloader reads:
        <data_file_dir>/noisy/denoise.txt
        <data_file_dir>/rainy/rainTrain.txt
        <data_file_dir>/hazy/hazy_outside.txt

Usage
    python prepare_data.py --data_root /path/to/dfpir-ds/data/data

where --data_root is the folder that contains `Train/` and `test/`.
"""
import argparse
import os
import re
import shutil

IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp')


def list_imgs(d):
    if not os.path.isdir(d):
        return []
    return sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXTS))


def fix_test_naming(directory, prefix):
    if not os.path.isdir(directory):
        return
    for fname in list_imgs(directory):
        nums = re.findall(r'\d+', fname)
        if nums:
            expected = f"{prefix}{int(nums[0]):03d}{os.path.splitext(fname)[1]}"
            if fname != expected:
                os.rename(os.path.join(directory, fname),
                          os.path.join(directory, expected))


def main():
    p = argparse.ArgumentParser(description="Prepare DFPIR-DAB data lists")
    p.add_argument('--data_root', required=True,
                   help='folder containing Train/ and test/ (e.g. .../dfpir-ds/data/data)')
    p.add_argument('--data_file_dir', default='data_dir/',
                   help='where to write the txt lists (default: data_dir/)')
    args = p.parse_args()

    root = args.data_root
    train_den = os.path.join(root, "Train/Denoise/")
    train_rainy = os.path.join(root, "Train/Derain/rainy/")
    train_gt = os.path.join(root, "Train/Derain/gt/")
    train_syn = os.path.join(root, "Train/Dehaze/synthetic/")
    train_orig = os.path.join(root, "Train/Dehaze/original/")
    test_den = os.path.join(root, "test/denoise/bsd68/")
    test_rain_in = os.path.join(root, "test/derain/Rain100L/input/")
    test_rain_tgt = os.path.join(root, "test/derain/Rain100L/target/")
    test_haz_in = os.path.join(root, "test/dehaze/input/")
    test_haz_tgt = os.path.join(root, "test/dehaze/target/")

    missing = [d for d in [train_den, train_rainy, train_gt, train_syn, train_orig,
                           test_den, test_rain_in, test_rain_tgt, test_haz_in, test_haz_tgt]
               if not os.path.isdir(d)]
    if missing:
        print("WARNING: these expected folders are missing:")
        for d in missing:
            print("   ", d)

    # 1. remove notebook checkpoint folders
    for d in [train_den, train_rainy, train_gt, train_syn, train_orig,
              test_den, test_rain_in, test_rain_tgt, test_haz_in, test_haz_tgt]:
        ckpt = os.path.join(d, ".ipynb_checkpoints")
        if os.path.exists(ckpt):
            shutil.rmtree(ckpt)

    # 2. file name normalisation
    for directory in [train_syn, train_orig]:
        if os.path.isdir(directory):
            for fname in os.listdir(directory):
                if fname.startswith("wed_"):
                    new_name = re.sub(r'^wed_(\d+)', r'wed\1', fname)
                    os.rename(os.path.join(directory, fname),
                              os.path.join(directory, new_name))
                    fname = new_name
                if directory == train_orig and fname.lower().endswith('.jpg'):
                    src = os.path.join(directory, fname)
                    dst = os.path.join(directory, os.path.splitext(fname)[0] + ".png")
                    os.rename(src, dst)

    if os.path.isdir(test_haz_tgt):
        for fname in os.listdir(test_haz_tgt):
            if fname.lower().endswith('.jpg'):
                os.rename(os.path.join(test_haz_tgt, fname),
                          os.path.join(test_haz_tgt, os.path.splitext(fname)[0] + ".png"))

    fix_test_naming(test_rain_in, "rain-")
    fix_test_naming(test_rain_tgt, "norain-")

    # 3. txt lists used by PromptTrainDataset
    out = args.data_file_dir
    os.makedirs(os.path.join(out, "noisy"), exist_ok=True)
    os.makedirs(os.path.join(out, "rainy"), exist_ok=True)
    os.makedirs(os.path.join(out, "hazy"), exist_ok=True)

    den = list_imgs(train_den)
    with open(os.path.join(out, "noisy/denoise.txt"), "w") as f:
        f.write("\n".join(den) + "\n")

    rain = list_imgs(train_rainy)
    with open(os.path.join(out, "rainy/rainTrain.txt"), "w") as f:
        f.write("\n".join("rainy/" + n for n in rain) + "\n")

    orig_stems = {os.path.splitext(fn)[0] for fn in list_imgs(train_orig)}
    matched = [hf for hf in list_imgs(train_syn)
               if os.path.splitext(hf)[0].split('_')[0] in orig_stems]
    with open(os.path.join(out, "hazy/hazy_outside.txt"), "w") as f:
        f.write("\n".join("synthetic/" + n for n in matched) + "\n")

    print(f"denoise: {len(den)} | rain: {len(rain)} | haze pairs: {len(matched)}")
    print(f"Lists written to {out}")


if __name__ == '__main__':
    main()
