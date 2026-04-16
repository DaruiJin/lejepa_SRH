"""Compute per-channel mean and std of SRH dataset for normalization.

Usage:
    python compute_norm_stats.py --data_dir /path/to/SRH/data
    python compute_norm_stats.py --train_json /path/to/train.json

Scans all PNG images and computes the mean and std per channel (R, G, B).
Use the output values as --norm_mean and --norm_std in training scripts.
"""

import argparse
import json
import os
import glob
import numpy as np
from PIL import Image
from tqdm import tqdm


def compute_stats_from_paths(img_paths):
    """Compute mean and std across all images."""
    pixel_sum = np.zeros(3, dtype=np.float64)
    pixel_sq_sum = np.zeros(3, dtype=np.float64)
    n_pixels = 0

    for path in tqdm(img_paths, desc='Computing stats'):
        img = np.array(Image.open(path).convert('RGB'), dtype=np.float64) / 255.0
        # img is (H, W, 3)
        pixel_sum += img.sum(axis=(0, 1))
        pixel_sq_sum += (img ** 2).sum(axis=(0, 1))
        n_pixels += img.shape[0] * img.shape[1]

    mean = pixel_sum / n_pixels
    std = np.sqrt(pixel_sq_sum / n_pixels - mean ** 2)
    return mean, std


def main():
    parser = argparse.ArgumentParser(description='Compute normalization stats for SRH dataset')
    parser.add_argument('--data_dir', default=None, type=str,
                        help='Root directory with patient_id/img.png structure')
    parser.add_argument('--train_json', default=None, type=str,
                        help='JSON datalist with "data" key containing path entries')
    args = parser.parse_args()

    assert args.data_dir is not None or args.train_json is not None, \
        'Provide either --data_dir or --train_json'

    if args.data_dir is not None:
        img_paths = sorted(glob.glob(os.path.join(args.data_dir, '*', '*.png')))
    else:
        with open(args.train_json, 'r') as fp:
            data = json.load(fp)
        img_paths = [entry['path'] for entry in data['data']]

    print(f'Found {len(img_paths)} images')

    mean, std = compute_stats_from_paths(img_paths)

    print(f'\nPer-channel mean: ({mean[0]:.4f}, {mean[1]:.4f}, {mean[2]:.4f})')
    print(f'Per-channel std:  ({std[0]:.4f}, {std[1]:.4f}, {std[2]:.4f})')
    print(f'\nTo use in training:')
    print(f'  norm_mean = ({mean[0]:.4f}, {mean[1]:.4f}, {mean[2]:.4f})')
    print(f'  norm_std  = ({std[0]:.4f}, {std[1]:.4f}, {std[2]:.4f})')


if __name__ == '__main__':
    main()
