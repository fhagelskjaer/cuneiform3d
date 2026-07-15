#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
import numpy as np
from torch.utils.data import DataLoader
from util import FocalLoss, IOStream
import sklearn.metrics as metrics
import time

from data import Cuneiform32k
from model import LottoNet


def _init_():
    if not os.path.exists('outputs'):
        os.makedirs('outputs')
    if not os.path.exists('outputs/'+args.exp_name):
        os.makedirs('outputs/'+args.exp_name)
    if not os.path.exists('outputs/'+args.exp_name+'/'+'models'):
        os.makedirs('outputs/'+args.exp_name+'/'+'models')
    os.system('cp main_cuneiform.py outputs'+'/'+args.exp_name+'/'+'main_cuneiform.py.backup')
    os.system('cp model.py outputs' + '/' + args.exp_name + '/' + 'model.py.backup')
    os.system('cp util.py outputs' + '/' + args.exp_name + '/' + 'util.py.backup')
    os.system('cp data.py outputs' + '/' + args.exp_name + '/' + 'data.py.backup')

def split_val(args):
    ll = args.ll.split(",")
    
    ns = args.ns.split(",")
    ns = [int(value) for value in ns]

    fl = args.fl.split(",")
    fl = [int(value) for value in fl]
    
    dl = args.dl.split(",")
    dl = [int(value) for value in dl]
    
    kl = args.kl.split(",")
    kl = [int(value) for value in kl]
  
    assert(len(ns) == len(ll)+1)
    assert(len(ll) == len(fl))
    assert(len(ll) == len(dl))
    assert(len(ll) == len(kl))

    return ll, ns, fl, dl, kl


def train(args):

    _init_()

    io = IOStream('outputs/' + args.exp_name + '/run.log')
    io.cprint(str(args))

    ll, ns, fl, dl, kl = split_val(args)

    nv = args.use_nv
    ifs = 6 if nv else 3

    test_loader = DataLoader(Cuneiform32k(dataset=args.dataset, partition='test', ns=ns, nv=nv, kl=kl, dilation=dl), num_workers=16,
                             batch_size=args.test_batch_size, shuffle=False, drop_last=False)

    train_loader = DataLoader(Cuneiform32k(dataset=args.dataset, partition='train', ns=ns, nv=nv, kl=kl, dilation=dl), num_workers=16,
                              batch_size=args.batch_size, shuffle=True, drop_last=True)

    if args.dataset in ["cuneiform_small", "cuneiform_large", "cuneiform_xl"]: 
        output_channels = 4
    else:
        output_channels = 2

    device = torch.device("cuda" if args.cuda else "cpu")
    model = LottoNet(args, output_channels=output_channels, ns=ns, ll=ll, fl=fl, ifs=ifs, kl=kl, device=device).to(device)

    print(str(model))

    model = nn.DataParallel(model)
    print("Let's use", torch.cuda.device_count(), "GPUs!")

    if args.use_sgd:
        print("Use SGD")
        opt = optim.SGD(model.parameters(), lr=args.lr*100, momentum=args.momentum, weight_decay=args.wd)
    else:
        print("Use Adam")
        opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)

    if args.scheduler == 'cos':
        scheduler = CosineAnnealingLR(opt, args.epochs, eta_min=args.minlr)
    elif args.scheduler == 'step':
        scheduler = StepLR(opt, step_size=20, gamma=0.7)

    fl = FocalLoss(gamma=2) 
    criterion = fl.forward
    
    if len(args.model_path): 
        model.load_state_dict(torch.load(args.model_path))

    for epoch in range(args.epochs):
        ####################
        # Train
        ####################
        train_loss = 0.0
        count = 0.0
        model.train()
        train_pred = []
        train_true = []
        for data, idx, label in train_loader:
            data, idx, label = data.to(device), idx.to(device), label.to(device).squeeze()
            data = data.permute(0, 2, 1)
            batch_size = data.size()[0]
            opt.zero_grad()
            logits = model(data, idx)
            loss = criterion(logits, label)
            loss.backward()
            opt.step()
            preds = logits.max(dim=1)[1]
            count += batch_size
            train_loss += loss.item() * batch_size
            train_true.append(label.cpu().numpy())
            train_pred.append(preds.detach().cpu().numpy())
        if args.scheduler == 'cos':
            scheduler.step()
        elif args.scheduler == 'step':
            if opt.param_groups[0]['lr'] > args.minlr:
                scheduler.step()
            if opt.param_groups[0]['lr'] < args.minlr:
                for param_group in opt.param_groups:
                    param_group['lr'] = args.minlr

        train_true = np.concatenate(train_true)
        train_pred = np.concatenate(train_pred)
        outstr = 'Train %d, loss: %.6f, train acc: %.6f, train avg acc: %.6f' % (epoch,
                                                                                 train_loss*1.0/count,
                                                                                 metrics.accuracy_score(
                                                                                     train_true, train_pred),
                                                                                 metrics.balanced_accuracy_score(
                                                                                     train_true, train_pred))
        io.cprint(outstr)

        validate(model, test_loader, device, io)        
        torch.save(model.state_dict(), 'outputs/%s/models/model_last.t7' % args.exp_name)

def validate(model, test_loader, device, io):
    np.random.seed(0)
    count = 0.0
    model.eval()
    test_true = []
    test_pred = []
    t1 = time.time()
    for data, idx, label in test_loader:
        data, idx, label = data.to(device), idx.to(device), label.to(device).squeeze()
        data = data.permute(0, 2, 1)
        batch_size = data.size()[0]
        logits = model(data, idx)
        preds = logits.max(dim=1)[1]
        count += batch_size
        
        test_pred.append(preds.detach().cpu().numpy())
        if batch_size == 1:
            test_true.append(np.array([label.cpu().numpy()]))
        else:
            test_true.append(label.cpu().numpy())
    
    test_true = np.concatenate(test_true)
    test_pred = np.concatenate(test_pred)
    test_acc = metrics.accuracy_score(test_true, test_pred)
    avg_per_class_acc = metrics.balanced_accuracy_score(test_true, test_pred)
    t2 = time.time()
    outstr = 'Test :: test acc: %.6f, test avg acc: %.6f'%(test_acc, avg_per_class_acc)
    io.cprint(outstr)
    io.cprint( metrics.classification_report(test_true, test_pred) )
    print( "Lasting:", t2 - t1 )

    return test_acc
 
 

def test_model(model, test_loader, device):
    np.random.seed(0)

    test_true = []
    test_pred = []
    test_pred_logits = []
    t1 = time.time()
    for data, idx, label in test_loader:
        data, idx, label = data.to(device), idx.to(device), label.to(device).squeeze()
        data = data.permute(0, 2, 1)
        batch_size = data.size()[0]
        logits = model(data, idx)
        preds = logits.max(dim=1)[1]
        test_pred.append(preds.detach().cpu().numpy())
        test_pred_logits.append(logits.detach().cpu().numpy())
        if batch_size == 1:
            test_true.append(np.array([label.cpu().numpy()]))
            continue
        test_true.append(label.cpu().numpy())
    test_true = np.concatenate(test_true)
    test_pred = np.concatenate(test_pred)

    test_pred_logits = np.concatenate(test_pred_logits)

    test_acc = metrics.accuracy_score(test_true, test_pred)
    avg_per_class_acc = metrics.balanced_accuracy_score(test_true, test_pred)
    t2 = time.time()
    outstr = 'Test :: test acc: %.6f, test avg acc: %.6f'%(test_acc, avg_per_class_acc)
    print(outstr)
    print( metrics.classification_report(test_true, test_pred) )
    print( "Confusion Matrix:")
    print( metrics.confusion_matrix(test_true, test_pred) )
    print( "Lasting:", t2 - t1 )

    return test_acc

def test(args):
    
    ll, ns, fl, dl, kl = split_val(args)

    nv = args.use_nv
    ifs = 6 if nv else 3

    test_loader = DataLoader(Cuneiform32k(dataset=args.dataset, partition='test', ns=ns, nv=nv, kl=kl, dilation=dl), num_workers=16,
                             batch_size=args.test_batch_size, shuffle=False, drop_last=False)

    if args.dataset in ["cuneiform_small", "cuneiform_large", "cuneiform_xl"]: 
        output_channels = 4
    else:
        output_channels = 2

    device = torch.device("cuda" if args.cuda else "cpu")
    model = LottoNet(args, output_channels=output_channels, ns=ns, ll=ll, fl=fl, ifs=ifs, kl=kl, device=device).to(device)

    if args.model_path[-2:] == "t7":
        model = nn.DataParallel(model)
        model.load_state_dict(torch.load(args.model_path))
        model = model.eval()
        for param in model.parameters():
            param.requires_grad = False
    else:
        model = torch.load(args.model_path)
        model.eval()

    test_model(model, test_loader, device)


if __name__ == "__main__":
    # Training settings
    parser = argparse.ArgumentParser(description='Point Cloud Recognition')
    parser.add_argument('--ll', type=str, default='', metavar='N',
                        help='variables')
    parser.add_argument('--ns', type=str, default='', metavar='N',
                        help='variables')
    parser.add_argument('--fl', type=str, default='', metavar='N',
                        help='variables')
    parser.add_argument('--dl', type=str, default='', metavar='N',
                        help='variables')
    parser.add_argument('--kl', type=str, default='', metavar='N',
                        help='variables')
    parser.add_argument('--use_nv', type=bool, default=True,
                        help='Use Normal Vector')
    parser.add_argument('--dataset', type=str, default='cuneiform_32k', metavar='N',)
    parser.add_argument('--exp_name', type=str, default='exp', metavar='N',
                        help='Name of the experiment')
    parser.add_argument('--batch_size', type=int, default=32, metavar='batch_size',
                        help='Size of batch)')
    parser.add_argument('--test_batch_size', type=int, default=16, metavar='batch_size',
                        help='Size of batch)')
    parser.add_argument('--epochs', type=int, default=250, metavar='N',
                        help='number of episode to train ')
    parser.add_argument('--use_sgd', type=bool, default=False,
                        help='Use SGD')
    parser.add_argument('--lr', type=float, default=0.001, metavar='LR',
                        help='learning rate (default: 0.001, 0.1 if using sgd)')
    parser.add_argument('--minlr', type=float, default=0.00001, metavar='LR',
                        help='minimum learning rate (default: 0.00001, 0.001 if using sgd)')
    parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                        help='SGD momentum (default: 0.9)')
    parser.add_argument('--scheduler', type=str, default='cos', metavar='N',
                        choices=['cos', 'step'],
                        help='Scheduler to use, [cos, step]')
    parser.add_argument('--no_cuda', type=bool, default=False,
                        help='enables CUDA training')
    parser.add_argument('--seed', type=int, default=1, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--eval', type=bool,  default=False,
                        help='evaluate the model')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='initial dropout rate')
    parser.add_argument('--wd', type=float, default=0.00001,
                        help='weight decay')
    parser.add_argument('--emb_dims', type=int, default=1024, metavar='N',
                        help='Dimension of embeddings')
    parser.add_argument('--model_path', type=str, default='', metavar='N',
                        help='Pretrained model path')

    args = parser.parse_args()

    args.cuda = not args.no_cuda and torch.cuda.is_available()
    torch.manual_seed(args.seed)
    if args.cuda:
        print(
            'Using GPU : ' + str(torch.cuda.current_device()) + ' from ' + str(torch.cuda.device_count()) + ' devices')
        torch.cuda.manual_seed(args.seed)
    else:
        print('Using CPU')

    if not args.eval:
        train(args)
    else:
        test(args)
