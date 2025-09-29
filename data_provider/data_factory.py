"""
Dataset factory and loader builder.

Sections:
- data_dict: map dataset key to Dataset class
- data_provider: construct dataset and DataLoader per split
"""
from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute, Dataset_Custom, Dataset_Solar, Dataset_PEMS
from torch.utils.data import DataLoader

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
    'exchange': Dataset_Custom
}


def data_provider(args, flag):
    Data = data_dict[args.dataset]

    if flag == 'test':
        shuffle_flag = False
        drop_last = True
        batch_size = 1  # bsz=1 for evaluation
        freq = args.freq
    elif flag == 'val':
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size  # bsz for train and valid
        freq = args.freq
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size  # bsz for train and valid
        freq = args.freq

    data_set = Data(
        root_path='',
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        freq=freq,
    )
    print(flag, len(data_set))
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        drop_last=drop_last)
    return data_set, data_loader
