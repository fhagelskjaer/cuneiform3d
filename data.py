#!/usr/bin/env python
# -*- coding: utf-8 -*-


import os
import glob
import h5py
import numpy as np
from torch.utils.data import Dataset
from sklearn.neighbors import KDTree
    

def computeknn(data,kl,ns,dl): 
    knn_list = []
    for i in range(len(ns)-1):
        n = ns[i]
        kd_tree = KDTree(data[:n,:3])

        if dl[i] > 1:
            knn = kd_tree.query(data[:ns[i+1],:3], k=(kl[i]*dl[i])+1)[1]
            knn = knn[:,1:]
            knn = knn.transpose()
            np.random.shuffle(knn)
            knn = knn.transpose()
            knn = knn[:,:kl[i]]
        else:
            knn = kd_tree.query(data[:ns[i+1],:3], k=kl[i]+1)[1]
            knn = knn[:,1:]
        knn_list.append(knn.flatten())
    knn_con = np.concatenate(knn_list, axis=0)
    return knn_con


def load_data_cuneiform(partition, dataset):
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    all_data = []
    all_label = []
    for h5_name in glob.glob(os.path.join(DATA_DIR, dataset, '*%s*.h5'%partition)):
        f = h5py.File(h5_name, 'r+')
        data = f['data'][:].astype('float32')
        label = f['label'][:].astype('int64')
        f.close()
        all_data.append(data)
        all_label.append(label)
    all_data = np.concatenate(all_data, axis=0)
    all_label = np.concatenate(all_label, axis=0)
    return all_data, all_label


class Cuneiform32k(Dataset):
    def __init__(self, dataset, kl, ns, nv, dilation, partition='train'):

        self.data, self.label = load_data_cuneiform(partition, dataset)

        self.partition = partition  
        self.kl = kl
        self.ns = ns
        self.nv = nv
        self.dl = dilation

    def __getitem__(self, item):
        data = self.data[item][:self.ns[0],:]
        label = self.label[item]
       
        if not self.nv:
            data = data[:,:3]
        
        if self.partition == 'train':
            variance = np.var(data, axis=0)
            std_sample = abs(variance * 0.03 * np.random.normal()) 
            N, C = data.shape
            jitter = np.clip(std_sample * np.random.randn(N, C), -std_sample, std_sample)
            data += jitter

        np.random.shuffle(data)

        knn_con = computeknn(data,self.kl,self.ns,self.dl)

        return data, knn_con, label

    def __len__(self):
        return self.data.shape[0]
