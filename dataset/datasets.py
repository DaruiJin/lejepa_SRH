import os
import glob
from PIL import Image
from torch.utils import data


class SRHDataset(data.Dataset):
    """Dataset for SRH self-supervised learning.

    Expects data organized as:
        root_dir/patient_id/img1.png
        root_dir/patient_id/img2.png
        ...

    The datalist JSON should contain entries with a 'path' field pointing to
    individual PNG images. Images are loaded and transformed independently,
    so each __getitem__ call returns one image (multi-view augmentation is
    handled by the transform pipeline producing multiple crops).
    """

    def __init__(self, args, datalist, transforms, evaluate=False):
        self.args = args
        self.datalist = datalist
        self.transforms = transforms
        self.evaluate = evaluate

    def __len__(self):
        return len(self.datalist)

    def transform_data(self, x):
        return self.transforms(x).float()

    def __getitem__(self, index):
        item = self.datalist[index]
        img_path = item['path']
        image = Image.open(img_path).convert('RGB')
        label = item.get('label', -1)

        if self.evaluate:
            return self.transform_data(image), label

        # self-supervised: return 2 global crops + optional multicrops
        large_transforms, multicrop_transforms = self.transforms
        image_1 = large_transforms(image)
        image_2 = large_transforms(image)

        if self.args.multicrop > 0 and multicrop_transforms is not None:
            multicrop_images = [multicrop_transforms(image) for _ in range(self.args.multicrop)]
            return image_1, image_2, *multicrop_images, label

        return image_1, image_2, label


def build_datalist_from_dir(root_dir):
    """Scans a directory of patient folders and builds a flat list of image paths.

    Directory structure:
        root_dir/
            patient_001/
                img1.png
                img2.png
                ...
            patient_002/
                ...

    Returns a list of dicts: [{"path": "/full/path/to/img.png", "patient_id": "patient_001"}, ...]
    """
    datalist = []
    if not os.path.isdir(root_dir):
        raise ValueError(f'Root directory does not exist: {root_dir}')

    patient_dirs = sorted([
        d for d in os.listdir(root_dir)
        if os.path.isdir(os.path.join(root_dir, d))
    ])

    for patient_id in patient_dirs:
        patient_path = os.path.join(root_dir, patient_id)
        png_files = sorted(glob.glob(os.path.join(patient_path, '*.png')))
        for img_path in png_files:
            datalist.append({
                'path': img_path,
                'patient_id': patient_id,
            })

    print(f'Built datalist with {len(datalist)} images from {len(patient_dirs)} patients')
    return datalist
