#!/usr/bin/env python
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F


def knn(x, k):
    inner = -2*torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
 
    idx = pairwise_distance.topk(k=k, dim=-1)[1]
    return idx

def get_graph_feature_dgcnn(x, device, k=20, idx=None, dim9=False):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        if dim9 == False:
            idx = knn(x, k=k)
        else:
            idx = knn(x[:, 6:], k=k)

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1)*num_points

    idx = idx + idx_base

    idx = idx.view(-1)
 
    _, num_dims, _ = x.size()

    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size*num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims) 
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
    
    feature = torch.cat((feature-x, x), dim=3).permute(0, 3, 1, 2).contiguous()
  
    return feature

def get_graph_feature(x, k, idx, device):
    batch_size = x.size(0)
    num_points = x.size(2)
    new_num_points = idx.size(1)
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1)*num_points

    idx = idx + idx_base

    idx = idx.view(-1)
 
    _, num_dims, _ = x.size()

    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size*num_points, -1)[idx, :]
    feature = feature.view(batch_size, new_num_points, k, num_dims) 
    x = x.view(batch_size, num_points, 1, num_dims)[:,:new_num_points,:,:].repeat(1, 1, k, 1)
    
    feature = torch.cat((x, feature-x), dim=3).permute(0, 3, 1, 2).contiguous()
 
    return feature

def get_graph_feature_g(x, k, idx, device):
    batch_size = x.size(0)
    num_points = x.size(2)
    new_num_points = idx.size(1)
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1)*num_points

    idx = idx + idx_base

    idx = idx.view(-1)
 
    _, num_dims, _ = x.size()

    x = x.transpose(2, 1).contiguous()
    feature = x.view(batch_size*num_points, -1)[idx, :]
    feature = feature.view(batch_size, new_num_points, k, num_dims) 
    x = x.view(batch_size, num_points, 1, num_dims)[:,:new_num_points,:,:].repeat(1, 1, k, 1)

    feature = torch.cat((x, feature), dim=3).permute(0, 3, 1, 2).contiguous()
  
    return feature

def get_graph_feature_xpf(xf, k, idx, device):
    batch_size = xf.size(0)
    num_points = xf.size(2)
    
    new_num_points = idx.size(1)

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1)*num_points

    idx = idx + idx_base

    idx = idx.view(-1)
 
    xf = xf.view(batch_size, -1, num_points)
    _, num_dims, _ = xf.size()

    xf = xf.transpose(2, 1).contiguous()
    feature = xf.view(batch_size*num_points, -1)[idx, :]
    feature = feature.view(batch_size, new_num_points, k, num_dims)

    xf = xf.view(batch_size, num_points, 1, num_dims)[:,:new_num_points,:,:].repeat(1, 1, k, 1)
    
    feature = feature-xf
    feature = feature.permute(0, 3, 1, 2).contiguous()
  
    return feature

def get_graph_feature_xp(x, xf, k=20, idx=None, dim9=False):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        if dim9 == False:
            idx = knn(x, k=k)
        else:
            idx = knn(x[:, 6:], k=k)
    device = torch.device('cuda')

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1)*num_points

    idx_out = idx

    idx = idx + idx_base

    idx = idx.view(-1)
 
    xf = xf.view(batch_size, -1, num_points)
    _, num_dims, _ = xf.size()

    xf = xf.transpose(2, 1).contiguous()
    feature = xf.view(batch_size*num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims) 
    xf = xf.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
    
    feature = feature - xf
    feature = feature.permute(0, 3, 1, 2).contiguous()
  
    return feature, idx_out



class LottoNet(nn.Module):
    def __init__(self, args, ns, ll, fl, kl, device, output_channels=4, ifs=3):
        super(LottoNet, self).__init__()
        self.kl = kl
        self.ns = ns
        self.device = device

        bias = False
        self.layers = ll
        self.conv_list = []

        self.conv_list = nn.ModuleList()

        con_embedding_size = 0

        for index, layer in enumerate(self.layers):
            if index == 0:
                size = self.layer_lookup(layer, ifs, None)
            else:
                size = self.layer_lookup(layer, ifs, fl[index - 1])
            self.conv_list.append( nn.Sequential(
                                     nn.BatchNorm2d(size),
                                     nn.Conv2d(size, fl[index], kernel_size=1, bias=bias),
                                     nn.LeakyReLU(negative_slope=0.2)) )
            
            con_embedding_size += fl[index]

        ####
        dgcnn_size = 256
        con_embedding_size += dgcnn_size
        self.conv4 = nn.Sequential(nn.Conv2d(fl[-1]*2, dgcnn_size, kernel_size=1, bias=False),
                                   nn.BatchNorm2d(dgcnn_size),
                                   nn.LeakyReLU(negative_slope=0.2))
        ####

        self.convemb = nn.Sequential(nn.Conv1d(con_embedding_size, args.emb_dims, kernel_size=1, bias=False),
                                   nn.BatchNorm1d(args.emb_dims),
                                   nn.LeakyReLU(negative_slope=0.2))


        self.linear1 = nn.Sequential(nn.Linear(args.emb_dims, 512, bias=False),
                                     nn.BatchNorm1d(512),
                                     nn.LeakyReLU(negative_slope=0.2))

        self.dp1 = nn.Dropout(p=args.dropout)

        self.linear2 = nn.Sequential(nn.Linear(512, 256, bias=False),
                                     nn.BatchNorm1d(256),
                                     nn.LeakyReLU(negative_slope=0.2))

        self.dp2 = nn.Dropout(p=args.dropout)

        self.linear3 = nn.Linear(256, output_channels, bias=False)

    def layer_lookup(self, layer_type, ifs, fs):
        if layer_type == "ipl":
            size = -3+(ifs*2)
        if layer_type == "ipl_fgl":
            size = -3+ifs*2+fs*2
        if layer_type == "ipl_fgg":
            size = -3+(ifs*2)+(fs*2)
        if layer_type == "iXl":
            size = ifs
        if layer_type == "igl":
            size = ifs*2
        if layer_type == "igg":
            size = ifs*2
        if layer_type == "iXl_fgl":
            size = ifs+fs*2
        if layer_type == "iXl_fgg":
            size = ifs+fs*2
        if layer_type == "igl_fgl":
            size = ifs*2+fs*2
        if layer_type == "igl_fgg":
            size = ifs*2+fs*2
        if layer_type == "igg_fgg":
            size = ifs*2+fs*2
        if layer_type == "fgg":
            size = fs*2
        if layer_type == "fgl":
            size = fs*2
        return size


    def conv_layer(self, xin, xp, idx, dim, conv, layer_type, k, device):
        if layer_type == "ipl":
            x = get_graph_feature(xp, k=k, idx=idx, device=device)
            x = x[:,3:,:,:]
        elif layer_type == "ipl_fgg":
            xg = get_graph_feature(xp, k=k, idx=idx, device=device)
            xg = xg[:,3:,:,:]
            x = get_graph_feature_g(xin, k=k, idx=idx, device=device)
            x = torch.cat((xg, x), dim=1)
        elif layer_type == "ipl_fgg":
            xg = get_graph_feature(xp, k=k, idx=idx, device=device)
            xg = xg[:,3:,:,:]
            x = get_graph_feature(xin, k=k, idx=idx, device=device)
            x = torch.cat((xg, x), dim=1)
        elif layer_type == "iXl":
            x = get_graph_feature_xpf(xp, k=k, idx=idx, device=device)
        elif layer_type == "igl":
            x = get_graph_feature(xp, k=k, idx=idx, device=device)
        elif layer_type == "igg":
            x = get_graph_feature_g(xp, k=k, idx=idx, device=device)
        elif layer_type == "iXl_fgl":
            xg = get_graph_feature_xpf(xp, k=k, idx=idx, device=device)
            x = get_graph_feature(xin, k=k, idx=idx, device=device)
            x = torch.cat((xg, x), dim=1)
        elif layer_type == "iXl_fgg":
            xg = get_graph_feature_xpf(xp, k=k, idx=idx, device=device)
            x = get_graph_feature_g(xin, k=k, idx=idx, device=device)
            x = torch.cat((xg, x), dim=1)
        elif layer_type == "igl_fgl":
            xg = get_graph_feature(xp, k=k, idx=idx, device=device)
            x = get_graph_feature(xin, k=k, idx=idx, device=device)
            x = torch.cat((xg, x), dim=1)
        elif layer_type == "igl_fgg":
            xg = get_graph_feature(xp, k=k, idx=idx, device=device)
            x = get_graph_feature_g(xin, k=k, idx=idx, device=device)
            x = torch.cat((xg, x), dim=1)
        elif layer_type == "igg_fgg":
            xg = get_graph_feature_g(xp, k=k, idx=idx, device=device)
            x = get_graph_feature_g(xin, k=k, idx=idx, device=device)
            x = torch.cat((xg, x), dim=1)
        elif layer_type == "fgg":
            x = get_graph_feature_g(xin, k=k, idx=idx, device=device)
        elif layer_type == "fgl":
            x = get_graph_feature(xin, k=k, idx=idx, device=device)
        else:
            print("layer type not implemented")
            

        x = conv(x)
        xout = x.max(dim=-1, keepdim=False)[0]
       
        
        xp = xp[:,:,:dim]
        xout = xout[:,:,:dim]
        return xout, xp


########################

    def forward(self, x, idx_val):
        batch_size = x.size(0)

        idx_list = []
        dim_list = []


        current_lenght = 0
        for ns_index in range(len(self.layers)):
            lenght_add = self.ns[ns_index+1]*self.kl[ns_index]
            idx_val_knn = idx_val[:, current_lenght:lenght_add+current_lenght]
            idx_val_knn = idx_val_knn.view(batch_size, self.ns[ns_index+1], self.kl[ns_index])
            current_lenght += lenght_add
            idx_list.append( idx_val_knn )
            dim_list.append( self.ns[ns_index] )
        dim_list.append( self.ns[-1] )

        xp = x
        x_val_list = []

        x1, xp = self.conv_layer(None, xp, idx_list[0], self.ns[1], self.conv_list[0], self.layers[0], self.kl[0], device=self.device)
        x_val_list.append(x1) 

        for ns_index in range(len(self.layers) - 1):
            x_val, xp = self.conv_layer(x_val_list[ns_index], xp, idx_list[ns_index+1], dim_list[ns_index+2], self.conv_list[ns_index+1], self.layers[ns_index+1], self.kl[ns_index+1], device=self.device)
            x_val_list.append(x_val)
        
        x_val_emb = []
        for ns_index in range(len(self.layers)):
            x_val_emb.append(x_val_list[ns_index][:,:,: self.ns[-1]])

        ####

        xg = get_graph_feature_dgcnn(x_val_emb[-1], k=16, device=self.device)
        xg = self.conv4(xg)
        x4 = xg.max(dim=-1, keepdim=False)[0]
        x_val_emb.append(x4)

        ####

        x = torch.cat((x_val_emb), dim=1)
        
        x = self.convemb(x)
        xmax = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        x = xmax

        x = self.linear1(x)
        x = self.dp1(x)
        x = self.linear2(x)
        x = self.dp2(x)
        x = self.linear3(x)
        
        return x
    