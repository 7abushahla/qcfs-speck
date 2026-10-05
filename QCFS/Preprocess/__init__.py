from .getdataloader import *

def datapool(DATANAME, batchsize, workers=4, generator=None):
    if DATANAME.lower() == 'cifar10':
        return GetCifar10(batchsize, workers=workers, generator=generator)
    elif DATANAME.lower() == 'cifar100':
        return GetCifar100(batchsize, workers=workers)
    elif DATANAME.lower() == 'imagenet':
        return GetImageNet(batchsize)
    else:
        print("still not support this model")
        exit(0)