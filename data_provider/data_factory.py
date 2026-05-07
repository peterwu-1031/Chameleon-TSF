"""
Dataset factory and loader builder.

Sections:
- data_dict: map dataset key to Dataset class
- data_provider: construct dataset and DataLoader per split
"""
from data_provider.data_loader import (
    Dataset_ETT_hour,
    Dataset_ETT_minute,
    Dataset_Custom,
    Dataset_Solar,
    Dataset_PEMS_NPZ,
)
from torch.utils.data import DataLoader
try:
    import torch.distributed as dist
except Exception:
    dist = None

data_dict = {
    'etth1': Dataset_ETT_hour,
    'etth2': Dataset_ETT_hour,
    'ettm1': Dataset_ETT_minute,
    'ettm2': Dataset_ETT_minute,
    'ili': Dataset_Custom,
    'solar': Dataset_Solar,
    'traffic': Dataset_Custom,
    'weather': Dataset_Custom,
    'electricity': Dataset_Custom,
    'exchange': Dataset_Custom,
    'double-pendulum': Dataset_Custom,
    'pems03': Dataset_PEMS_NPZ,
    'pems04': Dataset_PEMS_NPZ,
    'pems07': Dataset_PEMS_NPZ,
    'pems08': Dataset_PEMS_NPZ,
}


def data_provider(args, flag):
    Data = data_dict[args.dataset]

    if flag == 'test' or flag == 'val':
        shuffle_flag = False
    else:
        shuffle_flag = True
        
    # When cudagraphs are enabled (mixer=False + compile=True), require fixed batch shapes.
    drop_last = (args.compile and (not args.mixer))
    batch_size = args.batch_size
    pin_memory = True

    data_set = Data(
        root_path='',
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.seq_len, args.pred_len],
        features='M',
        target='OT',
        freq='h',
    )
    # Distributed sampler if process group initialized
    sampler = None
    if (dist is not None) and dist.is_available() and dist.is_initialized():
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(
            dataset=data_set,
            shuffle=shuffle_flag,
            drop_last=drop_last,
        )
        shuffle_flag = False

    # Size printing handled centrally after all splits are loaded
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        sampler=sampler,
        drop_last=drop_last,
        pin_memory=pin_memory
    )
    return data_set, data_loader