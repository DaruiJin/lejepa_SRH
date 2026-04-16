import numpy as np
import wandb
import os
import json
from torch.utils import data
import tqdm
import torch
import torch.distributed as dist


class Trainer:
    """Base trainer class"""

    def __init__(self, args):
        self.args = args

        # init distributed training if runtime environment is set up for it
        self.init_distributed()

        # save arguments in output path
        if self.args.rank == 0:
            # if not os.path.exists(self.args.output_path):
            os.makedirs(self.args.output_path, exist_ok=True)
            # else:
                # raise Warning('Output path already exists!')
            with open(f'{self.args.output_path}/config.json', 'w') as fp:
                json.dump(vars(self.args), fp, indent=4)
                print(vars(self.args))

        # initialize device to use
        self.device = self.resolve_device(self.args.device)
        self.args.device = str(self.device)

        # save once at end of training...
        if self.args.save_interval == -1:
            self.args.save_interval = self.args.num_epochs

        # empty inits (define in outer scope)
        self.Dataset_Class = None
        self.train_transforms = None
        self.eval_transforms = None
        self.model = None
        self.optimizer = None

        # inits to be defined when getting data
        self.train_folds = None
        self.val_folds = None
        self.train_data = None
        self.val_data = None
        self.test_data = None

        # load datalists and save them to output folder
        self.do_val_test = True
        self.get_datalists()

    @staticmethod
    def resolve_device(device_arg):
        if isinstance(device_arg, torch.device):
            return device_arg

        if isinstance(device_arg, int):
            if torch.cuda.is_available():
                return torch.device(f'cuda:{device_arg}')
            return torch.device('cpu')

        device_str = str(device_arg).strip().lower()
        if device_str == 'cpu':
            return torch.device('cpu')
        if device_str.startswith('cuda'):
            if not torch.cuda.is_available():
                raise ValueError(f'CUDA device requested but CUDA is not available: {device_arg}')
            return torch.device(device_str)
        if device_str.isdigit():
            if torch.cuda.is_available():
                return torch.device(f'cuda:{device_str}')
            return torch.device('cpu')

        raise ValueError(f'Unsupported device argument: {device_arg}')

    def init_model_and_optimizer(self):
        raise NotImplementedError

    def train_one_epoch(self, dataloader):
        raise NotImplementedError

    def evaluate(self, dataloader, stage):
        raise NotImplementedError

    def validate(self, dataloader):
        return self.evaluate(dataloader, stage='val')

    def test(self, dataloader):
        return self.evaluate(dataloader, stage='test')

    def compute_metrics(self, outputs, stage):
        raise NotImplementedError

    def init_distributed(self):
        if "WORLD_SIZE" in os.environ:
            self.args.world_size = int(os.environ["WORLD_SIZE"])
        else:
            self.args.world_size = 1

        if self.args.world_size > 1:
            if self.args.local_rank is not None:
                self.args.rank = self.args.local_rank
                self.args.device = self.args.local_rank
                assert torch.cuda.device_count() == self.args.world_size, 'set one GPU per process when using ' \
                                                                          'torch.distributed.launch!'
            elif "SLURM_PROCID" in os.environ:
                self.args.rank = int(os.environ['SLURM_PROCID'])
                self.args.device = 0
                assert torch.cuda.device_count() == 1, 'set one GPU per node in slurm for distributed training!'

            torch.cuda.set_device(self.args.device)
            print(f'CUDA device adjusted to device={self.args.device} for distributed training!')
            dist.init_process_group(
                backend='nccl', init_method='env://', world_size=self.args.world_size, rank=self.args.rank
            )
            print(f'Initialized (rank/world-size) {self.args.rank}/{self.args.world_size}')
        else:
            self.args.rank = 0
            print('Distributed not available, using standard train!')

    def apply_ddp_to_model(self):
        self.model = torch.nn.parallel.DistributedDataParallel(self.model, device_ids=[self.args.device])

    def get_datalists(self):
        with open(self.args.train_json, 'r') as fp:
            self.train_data = json.load(fp)
        if self.args.val_json == '':
            assert self.args.test_json == '', 'Validation set is required to choose best model when doing test!'
            self.do_val_test = False
        else:
            with open(self.args.val_json, 'r') as fp:
                self.val_data = json.load(fp)
            with open(self.args.test_json, 'r') as fp:
                self.test_data = json.load(fp)

        if self.args.rank == 0:
            with open(f'{self.args.output_path}/train_datalist.json', 'w') as fp:
                json.dump(self.train_data, fp, indent=4)
            if self.do_val_test:
                with open(f'{self.args.output_path}/val_datalist.json', 'w') as fp:
                    json.dump(self.val_data, fp, indent=4)
                with open(f'{self.args.output_path}/test_datalist.json', 'w') as fp:
                    json.dump(self.test_data, fp, indent=4)

    def get_kfolds(self):
        if self.args.fold_json is None:
            raise ValueError('If doing k-fold training, you need to define a fold json')

        self.do_val_test = True

        with open(self.args.fold_json, 'r') as fp:
            fold_json = json.load(fp)
            train_folds = fold_json['train']
            val_folds = fold_json['val']

        assert self.args.num_folds == len(train_folds), 'train json does not define folds equal to num_folds'
        assert self.args.num_folds == len(val_folds), 'val json does not define folds equal to num_folds'

        self.train_folds = train_folds
        self.val_folds = val_folds

        if self.args.rank == 0:
            with open(f'{self.args.output_path}/kfold_splits.json', 'w') as fp:
                json.dump(fold_json, fp)

    def get_train_iterator(self, datalist):
        train_ds = self.Dataset_Class(self.args, datalist, self.train_transforms, evaluate=False)
        if self.args.world_size > 1:
            train_sampler = data.distributed.DistributedSampler(train_ds, shuffle=True)
        else:
            train_sampler = None
        loader_params = {
            'batch_size': self.args.batch_size,
            'shuffle': (train_sampler is None),
            'pin_memory': self.device.type == 'cuda',
            'drop_last': self.args.drop_last,
            'num_workers': self.args.workers,
            'sampler': train_sampler
        }
        return data.DataLoader(train_ds, **loader_params)

    def get_eval_iterator(self, datalist):
        eval_ds = self.Dataset_Class(self.args, datalist, self.eval_transforms, evaluate=True)
        if self.args.world_size > 1:
            eval_sampler = data.distributed.DistributedSampler(eval_ds, shuffle=False)
        else:
            eval_sampler = None
        loader_params = {
            'batch_size': self.args.batch_size,
            'shuffle': False,
            'pin_memory': self.device.type == 'cuda',
            'drop_last': self.args.drop_last,
            'num_workers': self.args.workers,
            'sampler': eval_sampler
        }
        return data.DataLoader(eval_ds, **loader_params)

    def save_model(self, fold, epoch=None):
        if epoch is not None:
            if fold is None:
                model_path = f'{self.args.output_path}/model_weights_epoch_{epoch}.pt'
            else:
                model_path = f'{self.args.output_path}/model_weights_epoch_{epoch}_fold_{fold}.pt'
        else:
            if fold is None:
                model_path = f'{self.args.output_path}/best_model_weights.pt'
            else:
                model_path = f'{self.args.output_path}/best_model_weights_fold_{fold}.pt'
        torch.save(self.model.state_dict(), model_path)

    def load_best_model(self, fold):
        if fold is None:
            model_path = f'{self.args.output_path}/best_model_weights.pt'
        else:
            model_path = f'{self.args.output_path}/best_model_weights_fold_{fold}.pt'
        pretrained_dict = torch.load(model_path)
        model_dict = self.model.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
        if pretrained_dict == {}:
            raise Warning('No model weights were loaded!')
        model_dict.update(pretrained_dict)
        self.model.load_state_dict(model_dict)

    def configure_wandb_metrics(self):
        raise NotImplementedError

    @staticmethod
    def log_and_print_metrics(metrics, epoch):
        wandb.log(metrics, step=epoch)

        print(f'epoch: {epoch} || ', end='')
        for key in metrics:
            print(f'{key}: {metrics[key]} || ', end='')
        print()

    def gather_distributed_outputs(self, outputs):
        if self.args.world_size <= 1:
            return outputs
        else:
            if self.args.rank == 0:
                gathered_outputs = []
                for output in outputs:
                    gathered_output = [None for _ in range(self.args.world_size)]
                    dist.gather_object(output, gathered_output, dst=0)

                    if isinstance(output, list):
                        concat_list = []
                        for process_output in gathered_output:
                            concat_list.extend(process_output)
                        gathered_outputs.append(concat_list)
                    elif isinstance(output, int) or isinstance(output, float):
                        averaged_val = np.mean(gathered_output)
                        gathered_outputs.append(averaged_val)
                    else:
                        raise TypeError('Unexpected output type found when gathering outputs for distributed training!')
                return tuple(gathered_outputs)
            else:
                for output in outputs:
                    dist.gather_object(output, dst=0)
                return None

    def run(self):
        if self.args.num_folds == 1:
            self.init_model_and_optimizer()

            if self.args.world_size > 1:
                self.apply_ddp_to_model()

            if self.args.rank == 0:
                run = wandb.init(config=self.args, mode='offline')
                self.configure_wandb_metrics()
                print('Using standard train')
                self._run()
                run.finish()
            else:
                print('Using standard train')
                self._run()

        elif self.args.num_folds > 1:
            print('Using kfold crossval')
            if self.args.world_size > 1:
                raise ValueError('k-fold crossval not supported with distributed training!')
            self._run_kfold()

    def _run(self, fold=None):
        if fold is None:
            train_iter = self.get_train_iterator(self.train_data['data'])
            if self.do_val_test:
                val_iter = self.get_eval_iterator(self.val_data['data'])
        else:
            train_iter = self.get_train_iterator(self.train_folds[fold])
            if self.do_val_test:
                val_iter = self.get_eval_iterator(self.val_folds[fold])

        best_val_metric = -np.inf
        best_val_epoch = -1
        for epoch in range(self.args.num_epochs):

            print(f'========== epoch: {epoch} ==========')

            if self.args.world_size > 1:
                train_iter.sampler.set_epoch(epoch)

            train_outputs = self.train_one_epoch(tqdm.tqdm(train_iter))
            train_outputs = self.gather_distributed_outputs(train_outputs)
            if self.do_val_test:
                val_outputs = self.validate(tqdm.tqdm(val_iter))
                val_outputs = self.gather_distributed_outputs(val_outputs)

            if self.args.rank == 0:
                train_metrics, key_train_metric = self.compute_metrics(train_outputs, 'train')
                self.log_and_print_metrics(train_metrics, epoch)

                if self.do_val_test:
                    val_metrics, key_val_metric = self.compute_metrics(val_outputs, 'val')
                    self.log_and_print_metrics(val_metrics, epoch)

                    if key_val_metric > best_val_metric:
                        best_val_metric = key_val_metric
                        best_val_epoch = epoch
                        self.save_model(fold)
                        print(f'new best model at epoch: {epoch} with val metric: {best_val_metric}')

                if (epoch + 1) % self.args.save_interval == 0:
                    self.save_model(fold, epoch=epoch)

        if self.do_val_test:
            test_iter = self.get_eval_iterator(self.test_data['data'])
            print(f'testing with model saved on epoch {best_val_epoch} on rank {self.args.rank}')
            self.load_best_model(fold)
            test_outputs = self.test(tqdm.tqdm(test_iter))
            test_outputs = self.gather_distributed_outputs(test_outputs)

            if self.args.rank == 0:
                test_metrics, key_test_metric = self.compute_metrics(test_outputs, 'test')
                self.log_and_print_metrics(test_metrics, self.args.num_epochs - 1)
                print(f'test key metric of: {key_test_metric}')

    def _run_kfold(self):
        self.get_kfolds()
        run_name = None

        for fold in range(self.args.num_folds):
            run = wandb.init(config=self.args, reinit=True, mode='offline')
            self.init_model_and_optimizer()

            if fold == 0:
                run_name = run.name
            run.name = f'{run_name}_fold_{fold}'

            self.configure_wandb_metrics()
            run.config.fold_number = fold

            self._run(fold=fold)

            run.finish()
