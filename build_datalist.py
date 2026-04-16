"""Build a JSON datalist from a directory of SRH images.

Usage:
    python build_datalist.py --data_dir /path/to/SRH/data --output_json /path/to/train.json

Directory structure expected:
    data_dir/
        patient_001/
            img1.png
            img2.png
            ...
        patient_002/
            ...

Output JSON format:
    {"data": [{"path": "/full/path/to/img.png", "patient_id": "patient_001"}, ...]}
"""

import argparse
import json
from dataset.datasets import build_datalist_from_dir


def main():
    parser = argparse.ArgumentParser(description='Build JSON datalist from SRH image directory')
    parser.add_argument('--data_dir', required=True, type=str,
                        help='Root directory with patient_id/img.png structure')
    parser.add_argument('--output_json', required=True, type=str,
                        help='Output JSON file path')
    args = parser.parse_args()

    datalist = build_datalist_from_dir(args.data_dir)

    output = {'data': datalist}
    with open(args.output_json, 'w') as fp:
        json.dump(output, fp, indent=2)

    print(f'Wrote {len(datalist)} entries to {args.output_json}')


if __name__ == '__main__':
    main()
