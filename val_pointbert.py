from easydict import EasyDict
import yaml

from bertfiles.point_encoder import PointTransformer
from util import FocalLoss

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

import numpy as np

from data import load_data_cuneiform

from sklearn.metrics import accuracy_score
import sklearn.metrics as metrics


class MLPClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dims=(512, 256), num_classes=10, dropout=0.6):
        super(MLPClassifier, self).__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.LeakyReLU(negative_slope=0.2))
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


def merge_new_config(config, new_config):
    for key, val in new_config.items():
        if not isinstance(val, dict):
            if key == '_base_':
                with open(new_config['_base_'], 'r') as f:
                    try:
                        val = yaml.load(f, Loader=yaml.FullLoader)
                    except:
                        val = yaml.load(f)
                config[key] = EasyDict()
                merge_new_config(config[key], val)
            else:
                config[key] = val
                continue
        if key not in config:
            config[key] = EasyDict()
        merge_new_config(config[key], val)
    return config


def cfg_from_yaml_file(cfg_file):
    config = EasyDict()
    with open(cfg_file, 'r') as f:
        new_config = yaml.load(f, Loader=yaml.FullLoader)
    merge_new_config(config=config, new_config=new_config)
    return config


class LoadPointLLMFromBert:
    
    def __init__(self, point_bert_config_addr, use_color=True):

        print(f"Loading PointBERT config from {point_bert_config_addr}.")
        point_bert_config = cfg_from_yaml_file(point_bert_config_addr)
        if use_color:
            point_bert_config.model.point_dims = 6
        use_max_pool = getattr(point_bert_config.model, "use_max_pool", False)

        self.point_backbone = PointTransformer(point_bert_config.model, use_max_pool=use_max_pool)

    def load_point_backbone_checkpoint(self, checkpoint_path):
        self.point_backbone.load_checkpoint(checkpoint_path)


def precompute_models(model_bert, device, dataloader, num_of_points, dataset, use_color):
    
    torch.manual_seed(12)
    # load data
    data_train, label_train = dataloader("train", dataset)
    data_test, label_test = dataloader("test", dataset)

    print( f"Train data shape: {np.array(data_train).shape}, Test data shape: {np.array(data_test).shape}" )

    training_features = []

    point_dims = 3
    if use_color:
        point_dims = 6

    for point_cloud, label in zip(data_train, label_train):
        point_clouds = torch.from_numpy(point_cloud[:num_of_points,:point_dims]).to(torch.float32).to(device)
        x = model_bert.point_backbone( point_clouds.unsqueeze(0) )
        training_features.append( [x.detach().cpu().numpy(), label] )

    test_features = []

    for point_cloud, label in zip(data_test, label_test):
        point_clouds = torch.from_numpy(point_cloud[:num_of_points,:point_dims]).to(torch.float32).to(device)
        x = model_bert.point_backbone( point_clouds.unsqueeze(0) )
        test_features.append( [x.detach().cpu().numpy(), label] )

    # Prepare training and test data
    X_train = np.array([features[0] for features in training_features])
    y_train = np.array([features[1] for features in training_features])
    X_test = np.array([features[0] for features in test_features])
    y_test = np.array([features[1] for features in test_features])

    return X_train, y_train, X_test, y_test


def compute_simple_classifier(X_train, y_train, X_test, y_test):
    X_test = X_test.reshape(X_test.shape[0], -1)
    X_train = X_train.reshape(X_train.shape[0], -1)
    
    y_test = y_test.flatten()
    y_train = y_train.flatten()

    # Convert to PyTorch tensors
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_train_tensor = torch.FloatTensor(X_train).to(device)
    y_train_tensor = torch.LongTensor(y_train).to(device)
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    input_dim = X_train.shape[1]
    num_classes = len(np.unique(y_train))

    hidden_dims = (512, 256)
    dropout = 0.60
    learning_rate = 0.001
    weight_decay = 1e-4
    batch_size = 32
    print(
        f"\nTesting params: hidden={hidden_dims}, dropout={dropout}, "
        f"lr={learning_rate}, wd={weight_decay}, batch_size={batch_size}"
    )

    torch.manual_seed(0)
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    mlp = MLPClassifier(
        input_dim=input_dim,
        hidden_dims=hidden_dims,
        dropout=dropout,
        num_classes=num_classes,
    ).to(device)

    criterion = FocalLoss(gamma=2).forward
    optimizer = optim.Adam(mlp.parameters(), lr=learning_rate, weight_decay=weight_decay)
    num_epochs = 300

    mlp.train()
    for epoch in range(num_epochs):
        total_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = mlp(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 100 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss/len(train_loader):.4f}")

    mlp.eval()
    with torch.no_grad():
        train_outputs = mlp(X_train_tensor)
        _, train_pred = torch.max(train_outputs, 1)
        train_accuracy = accuracy_score(y_train, train_pred.cpu().numpy())
        print(f"Train Accuracy: {train_accuracy:.4f}")

        test_outputs = mlp(X_test_tensor)
        _, test_pred = torch.max(test_outputs, 1)
        test_accuracy = accuracy_score(y_test, test_pred.cpu().numpy())

    print(f"Test Accuracy: {test_accuracy:.4f}")
    print("Confusion Matrix:")
    print(metrics.classification_report(y_test, test_pred.cpu().numpy()))


def main():
    use_color = False
    point_bert_config_addr = "bertfiles/PointTransformer_8192point.yaml"
    model_addr = "bertfiles/ULIP-2-PointBERT-8k-xyz-pc-slip_vit_b-objaverse-pretrained.pt"

    print("===============================================")
    print(f"Use color: {use_color}")
    print(f"PointBERT config: {point_bert_config_addr}")
    print(f"Model addr: {model_addr}")
    print("===============================================")

    model_bert = LoadPointLLMFromBert(point_bert_config_addr=point_bert_config_addr, use_color=use_color)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_bert.point_backbone.to(device)
    model_bert.load_point_backbone_checkpoint(model_addr)

    model_bert.point_backbone.eval()
    model_bert.point_backbone.use_max_pool = True

    num_of_points = 8192
    for dataset in ["cuneiform_small", "cuneiform_large", "cuneiform_xl", "seal_presence", "left_side_sign", "front_back"]:
        print(f"Processing dataset: {dataset} with {load_data_cuneiform.__name__} and {num_of_points} points")
        try:
            X_train, y_train, X_test, y_test = precompute_models(
                model_bert=model_bert,
                device=device,
                dataloader=load_data_cuneiform,
                num_of_points=num_of_points,
                dataset=dataset,
                use_color=use_color,
            )
            compute_simple_classifier(X_train, y_train, X_test, y_test)
        except Exception as e:
            print(f"Error processing dataset {dataset} with {load_data_cuneiform.__name__}: {e}")

if __name__ == "__main__":
    main()
