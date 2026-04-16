import json
import torch
import wandb
from contextlib import nullcontext
from torchvision import transforms
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')
from math import ceil
from PIL import ImageFilter
from torch.cuda.amp import GradScaler, autocast

from utils.base_trainer import Trainer
from utils.defaut_args import parser
from utils.ssl_losses import SIGReg
from dataset.datasets import SRHDataset
from models.cnn import ResNetEncoder
from models.vit import ViTEncoder
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR


class GaussianBlur(object):
    """Gaussian blur transform"""
    def __init__(self, p=0.5, radius_min=0.1, radius_max=2.):
        self.prob = p
        self.radius_min = radius_min
        self.radius_max = radius_max

    def __call__(self, img):
        if torch.bernoulli(torch.tensor(self.prob)) == 0:
            return img

        radius = self.radius_min + torch.rand(1).item() * (self.radius_max - self.radius_min)
        return img.filter(ImageFilter.GaussianBlur(radius=radius))


class LeJEPATrainer(Trainer):
    """LeJEPA pretraining for SRH foundation model.

    Based on:
    - Paper: https://arxiv.org/pdf/2511.08544
    - Minimal codebase: https://github.com/rbalestr-lab/lejepa/blob/main/MINIMAL.md
    - Adapted from lejepa_histo with SRH-specific changes:
        * Removed H&E stain augmentation (not applicable to SRH)
        * Kept rotation augmentation (SRH images are rotation-invariant)
        * Online linear probe for training monitoring
        * Fixed SIGReg t_max/dt inconsistency
    """

    def __init__(self, args):
        self.run_task = 'SRH LeJEPA pretraining'
        print(f'Task={self.run_task}')
        super().__init__(args)

        self.args.drop_last = True
        print('Set drop_last=True for self-supervised training!')

        # loss func and optim and scheduler
        self.loss_fn = SIGReg()
        self.loss_fn = self.loss_fn.to(self.device)

        self.scheduler = None
        self.probe = None
        self.use_amp = self.device.type == 'cuda'
        self.scaler = GradScaler(enabled=self.use_amp)

        self.Dataset_Class = SRHDataset
        # SRH normalization: start with (0.5, 0.5, 0.5), can be tuned later
        self.norm_mean = (0.7896, 0.5444, 0.7975)
        self.norm_std = (0.1742, 0.1905, 0.1372)
        self.init_transforms()

    def init_model_and_optimizer(self):
        if 'resnet' in self.args.model_name:
            self.model = ResNetEncoder(self.args)
        elif 'vit' in self.args.model_name:
            self.model = ViTEncoder(self.args)
        else:
            raise NotImplementedError(f'Model {self.args.model_name} not implemented for LeJEPA trainer!')
        self.model = self.model.to(self.device)

        # online linear probe (from MINIMAL.md) for training monitoring
        embedding_dim = self.args.embedding_size
        self.probe = torch.nn.Sequential(
            torch.nn.LayerNorm(embedding_dim),
            torch.nn.Linear(embedding_dim, self.args.num_classes)
        ).to(self.device)

        # AdamW with two param groups (network + probe)
        g1 = {"params": self.model.parameters(), "lr": self.args.lr, "weight_decay": 5e-2}
        g2 = {"params": self.probe.parameters(), "lr": 1e-3, "weight_decay": 1e-7}
        self.optimizer = torch.optim.AdamW([g1, g2])

        step_per_ep = ceil(len(self.train_data['data']) / self.args.batch_size)
        s1 = LinearLR(
            self.optimizer,
            start_factor=0.01,
            total_iters=self.args.warmup * step_per_ep
        )
        s2 = CosineAnnealingLR(
            self.optimizer,
            T_max=(self.args.num_epochs - self.args.warmup) * step_per_ep,
            eta_min=1e-3
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[s1, s2],
            milestones=[self.args.warmup * step_per_ep]
        )

    def init_transforms(self):
        """Initialize SRH-specific image transforms.

        SRH images are grayscale-like fluorescence images. Adaptations from H&E pathology:
        - Keep rotation augmentation (SRH images are rotation-invariant)
        - Keep color jitter (helps with fluorescence intensity variation)
        - Keep Gaussian blur
        - Remove H&E stain augmentation (not applicable)
        - Remove Grayscale/Solarize (SRH has different characteristics)
        """
        largecrop = transforms.RandomResizedCrop((224, 224), scale=(0.14, 1.0))
        srh_augs = transforms.Compose([
            transforms.RandomVerticalFlip(),
            transforms.RandomHorizontalFlip(),
            transforms.RandomChoice([
                transforms.RandomRotation((0, 0)),
                transforms.RandomRotation((90, 90)),
                transforms.RandomRotation((180, 180)),
                transforms.RandomRotation((270, 270))
            ]),
            transforms.RandomApply([transforms.ColorJitter(0.8, 0.8, 0.8, 0.4)], p=0.8),
            GaussianBlur(p=0.5)
        ])
        normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=self.norm_mean, std=self.norm_std),
        ])
        largecrop_transforms = transforms.Compose([largecrop, srh_augs, normalize])

        # multicrops
        multicrop_transforms = None
        if self.args.multicrop > 0:
            multicrop = transforms.RandomResizedCrop((96, 96), scale=(0.05, 0.14))
            multicrop_transforms = transforms.Compose([multicrop, srh_augs, normalize])

        self.train_transforms = (largecrop_transforms, multicrop_transforms)
        self.eval_transforms = self.train_transforms

    def train_one_epoch(self, dataloader):
        self.model.train()
        self.probe.train()
        total_loss = 0
        n_iters = 0
        for batch_idx, batch in enumerate(dataloader):
            self.optimizer.zero_grad(set_to_none=True)
            autocast_context = autocast(enabled=True) if self.use_amp else nullcontext()

            with autocast_context:

                # unpack images and label (label is always the last element)
                *imgs, labels = batch
                labels = labels.to(self.device)
                imgs = [img.to(self.device) for img in imgs]
                batch_size = imgs[0].shape[0]
                all_features = self.model(imgs)
                feat_size = all_features.shape[-1]

                # split to get global features
                g1_features = all_features[:batch_size]
                g2_features = all_features[batch_size: batch_size * 2]

                # invariance loss: push all crops toward global crop average
                inv_loss = ((g1_features + g2_features) / 2 - all_features.view(-1, batch_size, feat_size)).square().mean()

                # SIGReg regularizer
                sigreg = self.loss_fn(all_features)

                # LeJEPA loss
                loss = (1 - self.args.lambd) * inv_loss + self.args.lambd * sigreg

                # online linear probe: only use samples with valid labels (label != -1)
                if self.args.num_classes > 0:
                    labeled_mask = labels >= 0
                    if labeled_mask.any():
                        emb_detached = g1_features.detach()[labeled_mask]
                        probe_logits = self.probe(emb_detached)
                        probe_loss = torch.nn.functional.cross_entropy(probe_logits, labels[labeled_mask])
                        loss = loss + probe_loss
                        with torch.no_grad():
                            probe_acc = (probe_logits.argmax(dim=1) == labels[labeled_mask]).float().mean().item()
                    else:
                        probe_loss = torch.tensor(0.0, device=self.device)
                        probe_acc = 0.0
                else:
                    probe_loss = torch.tensor(0.0, device=self.device)
                    probe_acc = 0.0

            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()
            n_iters += 1

            if batch_idx < self.args.debug_print_batches:
                print(
                    'debug_batch: '
                    f'{batch_idx} || '
                    f'inv_loss: {inv_loss.item():.6f} || '
                    f'sigreg_loss: {sigreg.item():.6f} || '
                    f'probe_loss: {probe_loss.item():.6f} || '
                    f'total_loss: {loss.item():.6f} || '
                    f'features_shape: {tuple(all_features.shape)} || '
                    f'labels_shape: {tuple(labels.shape)}'
                )

            wandb.log({
                'train/lejepa_loss': loss.item(),
                'train/inv_loss': inv_loss.item(),
                'train/sigreg_loss': sigreg.item(),
                'train/probe_loss': probe_loss.item(),
                'train/probe_acc': probe_acc,
            })

            if self.args.debug_batches > 0 and n_iters >= self.args.debug_batches:
                break

        return total_loss / n_iters,

    def evaluate(self, dataloader, stage):
        """
        Not implemented for LeJEPA (do not use a val or test dataset when training)
        """
        raise NotImplementedError

    def compute_metrics(self, outputs, stage):
        lejepa_loss = outputs[0]
        metrics_dict = {f'{stage}_lejepa_loss': lejepa_loss}
        key_metric = -metrics_dict[f'{stage}_lejepa_loss']
        return metrics_dict, key_metric

    def configure_wandb_metrics(self):
        wandb.config.run_task = self.run_task
        for stage in ['train', 'val', 'test']:
            wandb.define_metric(f"{stage}_lejepa_loss", summary="min")


if __name__ == "__main__":
    from dataset.datasets import build_datalist_from_dir

    # add LeJEPA-specific args
    parser.add_argument('--pretrained_path', default=None, type=str,
                        help='path to pretrained model')
    parser.add_argument('--use_pretrained', default=0, type=int,
                        help='whether to use pretrained model or not')
    parser.add_argument('--model_name', default='resnet50', type=str,
                        help='name of model (resnet18, resnet50, vit_tiny, vit_small, vit_base)')
    parser.add_argument('--embedding_size', default=512, type=int,
                        help='size of embedding for encoder output')
    parser.add_argument('--multicrop', default=6, type=int,
                        help='number of multicrops to use')
    parser.add_argument('--warmup', default=10, type=int,
                        help='number of epochs to warmup')
    parser.add_argument('--lambd', default=0.05, type=float,
                        help='lambda for lejepa loss weighting')
    parser.add_argument('--num_classes', default=10, type=int,
                        help='number of classes for online probe (monitoring only)')
    parser.add_argument('--data_dir', default=None, type=str,
                        help='root data directory (patient_id/img.png structure). '
                             'If provided, auto-generates train_json from directory scan.')
    parser.add_argument('--debug_batches', default=0, type=int,
                        help='if > 0, stop each epoch after this many batches for local debugging')
    parser.add_argument('--debug_print_batches', default=0, type=int,
                        help='print detailed loss values for the first N batches of each epoch')

    args = parser.parse_args()

    # auto-generate datalist from directory if data_dir is provided
    if args.data_dir is not None:
        import os
        datalist = build_datalist_from_dir(args.data_dir)
        train_data = {'data': datalist}

        # write auto-generated json
        auto_json_path = os.path.join(args.output_path, 'auto_train_datalist.json')
        os.makedirs(args.output_path, exist_ok=True)
        with open(auto_json_path, 'w') as fp:
            json.dump(train_data, fp, indent=2)
        args.train_json = auto_json_path
        print(f'Auto-generated train datalist with {len(datalist)} images -> {auto_json_path}')

    trainer = LeJEPATrainer(args)
    trainer.run()
