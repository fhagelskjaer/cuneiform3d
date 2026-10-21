# A novel network for classification of cuneiform tablet metadata

This repository contains the code, datasets and trained models for the paper "A novel network for classification of cuneiform tablet metadata" by [Frederik Hagelskjaer]. The code is implemented in Python and uses PyTorch for deep learning.

## Datasets

The datasets are located in data/ and are uploaded using git lfs. To download the datasets, you need to install git-lfs and run the following command:

```bash
git lfs install
git lfs pull
```

The data folder contains the following datasets:
* cuneiform_small
* cuneiform_large
* cuneiform_xl
* seal_presence
* left_side_sign
* front_back
* rotate

## Trained models

The trained models are located in outputs/ and are uploaded using git lfs. The trained models are downloaded along with the datasets and are named similarly.

## To test the models on the datasets, you can run the following script:

```bash
uv run main_cuneiform.py --ll "iXl,igl_fgg,fgg,fgg,fgg" --ns "32768,16384,8192,4096,2048,1024" --fl "32,32,64,64,64" --dl "1,1,2,2,1" --kl "16,16,16,16,16" --use_nv True --test_batch_size 2 --seed 1 --emb_dims 1024 --eval True --model_path outputs/cuneiform_xl/models/model_last.t7 --dataset cuneiform_xl
```

Simply change model_path and dataset to test on different datasets and models. The other parameters are the same as used in the paper.

## Network architecture

The network architecture is made modular so that it can easily be modified. It is controlled by the command line arguments: ll, ns, fl, dl, and kl. For each of these the correct parameters should be selected for each pyramid layer. They stand for: ll: feature aggregation type, ns: number points after sampling, fl: feature length, dl: dilation, kl: k-nearest neighbors. The network architecture is described in detail in the paper.

## PointBERT

To test the PointBERT model, first download model weights from [huggingface](https://huggingface.co/datasets/SFXX/ulip/blob/main/ULIP-2/pretrained_models/ULIP-2-PointBERT-8k-xyz-pc-slip_vit_b-objaverse-pretrained.pt) and place it in the bertfils/

You can then run the following script:

```bash
uv run val_pointbert.py
```
