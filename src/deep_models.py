import numpy as np
import torch
from torch import nn
from .data_loader import SUMMARY


def inputs(frame, curves, w):
    # One tensor per cell. Cycle 1 is the startup record. Fixed observation grid.
    seq = frame.set_index('cycle').reindex(range(2,w+1))[SUMMARY].to_numpy(dtype='float32')
    return np.concatenate([seq, curves[1:w,::10]],axis=1).astype('float32')


class BatteryNet(nn.Module):
    def __init__(self, kind, small=False):
        super().__init__()
        self.kind = kind
        widths = [8,12,16] if small else [32,64,128]
        h1,h2 = (16,8) if small else (64,32)
        if kind in ('cnn','hybrid'):
            layers = []
            channels = 2 if kind=='cnn' else 1
            for width in widths:
                layers.extend([nn.Conv1d(channels,width,5,padding=2),nn.BatchNorm1d(width),
                               nn.ReLU(),nn.MaxPool1d(2)])
                channels = width
            self.conv = nn.Sequential(*layers,nn.AdaptiveAvgPool1d(3),nn.Flatten())
        if kind != 'cnn':
            channels = 2*len(SUMMARY) if kind=='lstm' else 3*widths[-1]+2*len(SUMMARY)
            self.rnn1 = nn.LSTM(channels,h1,batch_first=True)
            self.rnn2 = nn.LSTM(h1,h2,batch_first=True)
        self.drop = nn.Dropout(.15)
        latent = 3*widths[-1] if kind=='cnn' else h2
        self.life_head = nn.Linear(latent,1)
        self.capacity_head = nn.Linear(latent,3)

    def forward(self,x):
        seq = x[:,:,:2*len(SUMMARY)]
        curves = x[:,:,2*len(SUMMARY):]
        if self.kind=='cnn':
            z = self.conv(torch.stack([curves[:,0],curves[:,-1]],dim=1))
        else:
            if self.kind=='hybrid':
                n,t,v = curves.shape
                conv = self.conv(curves.reshape(n*t,1,v)).reshape(n,t,-1)
                seq = torch.cat([seq,conv],dim=2)
            z,_ = self.rnn1(seq)
            z,_ = self.rnn2(self.drop(z))
            z = z[:,-1]
        z = self.drop(z)
        return torch.cat([self.life_head(z),self.capacity_head(z)],dim=1)


def normalize(x,mean,std):
    norm = np.nan_to_num((x-mean)/std,nan=0.,posinf=0.,neginf=0.).clip(-10,10)
    return np.concatenate([norm[:,:,:len(SUMMARY)],np.isfinite(x[:,:,:len(SUMMARY)]),
                           norm[:,:,len(SUMMARY):]],axis=2).astype('float32')


def device():
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'
