import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import os, argparse
from scipy import sparse
from collections import defaultdict
from model import  VAE_NF
from utils.util import dataloader, load_train_data
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def plot_tsne(movie_embeddings_np, values, embeddings_labels, name='tsne'):
    plt.clf()
    tsne = TSNE(n_components=2, perplexity=5, random_state=42)
    movie_embeddings_2d = tsne.fit_transform(movie_embeddings_np)
    
    plt.figure(figsize=(14, 10))
    
    colors = ['#6A0DAD', '#2A9D8F', '#E76F51']
    plot_order = [2, 1, 0]  
    
    for order_idx in plot_order:
        i = order_idx
        mask = embeddings_labels == i
        plt.scatter(movie_embeddings_2d[mask, 0], movie_embeddings_2d[mask, 1], 
                   s=120, alpha=0.15, color=colors[i], label=None)
    
    markers = ['o', '^', 's']  # Different marker shapes for each group
    alphas = [0.9, 0.5, 0.2]
    for order_idx in plot_order:
        i = order_idx
        mask = embeddings_labels == i
        plt.scatter(movie_embeddings_2d[mask, 0], movie_embeddings_2d[mask, 1], 
                   s=60, alpha=alphas[i], color=colors[i], 
                   marker=markers[i],
                   edgecolors='black',
                   linewidths=0.5,
                   label=f"{values[i]}")
    
    plt.legend(loc='upper right', fontsize=20)
    plt.title("t-SNE Visualization of Movie Embeddings", fontsize=14)
    plt.xlabel("t-SNE Component 1", fontsize=12)
    plt.ylabel("t-SNE Component 2", fontsize=12)
    
    # Add gridlines for better spatial reference
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    print(f"plots_tsne/{name}.png")
    plt.savefig(f"plots_tsne/{name}.png", dpi=300)


parser = argparse.ArgumentParser(description="")
parser.add_argument("-root", default="/your_root_directory")
parser.add_argument("-dataset", default="ml-20m")
parser.add_argument("-posterior", type=str, default='iaf')
parser.add_argument("-model", type=str, default='model.pt')


args = parser.parse_args()
dataset   = args.dataset
root      = args.root
data_dir  = "{}/data/{}".format(root, dataset)
chkpt_dir = "{}/checkpoints/{}/test".format(root, dataset)
use_cuda = True
device = torch.device("cuda" if use_cuda and torch.cuda.is_available() else "cpu")
print(device)

pro_dir = os.path.join(data_dir, 'large')
unique_sid = np.genfromtxt(os.path.join(pro_dir, 'unique_sid.txt'), dtype='str')
n_items = len(unique_sid)

train_data = load_train_data(os.path.join(pro_dir, 'train.csv'), n_items)

p_dims = [200, 600, n_items]
N = train_data.shape[0]
batch_size = 1000
print("Start Plotting...")
posterior_type = args.posterior
model_name = args.model

loaddata_train = dataloader(train_data)
idx = np.arange(N)
train_data = train_data.toarray()
train_data = torch.from_numpy(train_data)
interactions = train_data.sum(1)


values = [[5,5], [49,52], [350,400]]
legends = [5, 50, 350]


vae = VAE_NF(p_dims, 0.0, device, posterior_type).to(device)
vae.load_state_dict(torch.load(os.path.join(chkpt_dir, model_name+'.pt'), weights_only=True))
vae.eval()

inputs = []
embeddings = []
embeddings_labels = []
for idx, value in enumerate(values):
    indices = ((interactions >= value[0]) & (interactions <= value[1])).nonzero(as_tuple=True)[0]
    if len(indices) > 1000:
        sample_item = torch.randint(0, len(indices), (1000,))
        indices = indices[sample_item]
    X = train_data[indices].to(device)
    inputs.append(X)
    _, _, Z, _ = vae(X)
    embeddings.append(Z)
    embeddings_labels.append(torch.ones(len(Z))*idx)
embeddings = torch.cat(embeddings, dim=0)
embeddings_labels=torch.cat(embeddings_labels,dim=0)

embeddings = embeddings.detach().cpu().numpy()
embeddings_labels=embeddings_labels.cpu().numpy()

plot_tsne(embeddings, legends, embeddings_labels, name='{}'.format(model_name))
