import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import os, argparse
from scipy import sparse
from collections import defaultdict
from model import  VAE_NF
from utils.util import dataloader, load_train_data, load_tr_te_data, ndcg_at_k, recall_at_k

parser = argparse.ArgumentParser(description="")
parser.add_argument("-root", default="/home/long/PIAVAE")
parser.add_argument("-dataset", default="ml-20m")
# Model Definition
parser.add_argument("-posterior_type", type=str, default='iaf', help='iaf, vae, deeper_vae')
parser.add_argument("-prior_type", type=str, default='normal', help='normal, composition')
parser.add_argument("-model_type", type=str, default='shallow', help='shallow, hierachical_gated, rec')
parser.add_argument("-latent_dim", type=int, default=200)
parser.add_argument("-hidden_dim", type=int, default=600)

# Personal Item Alignemnt
parser.add_argument("-lambda_alignment", type=float, default=8.0)
parser.add_argument("-rho", type=float, default=5)
parser.add_argument("-lambda_scale", type=float, default=2.0)

parser.add_argument("-model", type=str, default='model.pt')

args = parser.parse_args()

dataset   = args.dataset
root      = args.root
data_dir  = "{}/data/{}".format(root, dataset)
chkpt_dir = "{}/checkpoints/{}".format(root, dataset)

use_cuda = True
device = torch.device("cuda" if use_cuda and torch.cuda.is_available() else "cpu")
print(device)

pro_dir = os.path.join(data_dir, 'preprocess')
unique_sid = np.genfromtxt(os.path.join(pro_dir, 'unique_sid.txt'), dtype='str')
n_items = len(unique_sid)

test_data_tr, test_data_te = load_tr_te_data(os.path.join(pro_dir, 'test_tr.csv'),
                                             os.path.join(pro_dir, 'test_te.csv'),
                                             n_items)

print('Average sequence lenth: ', test_data_tr.sum(1).mean())


N_test = test_data_tr.shape[0]
batch_size = 2000
print("Start testing...")
print("Number of test users: ", N_test)

print("Number of Item: ", n_items)

if args.lambda_alignment > 0:
	# support alignment with more flexible posterior
	args.posterior_type = 'iaf'
if args.prior_type == 'composition':
	# iaf is not comparative with composition prior
	args.posterior_type = 'vae'

vae = VAE_NF(input_dim=n_items, hidden_dim=args.hidden_dim, latent_dim=args.latent_dim,
			model_type=args.model_type, posterior_type=args.posterior_type, prior_type=args.prior_type).to(device)

model_name = args.model

vae.load_state_dict(torch.load(os.path.join(chkpt_dir, model_name+'.pt'), weights_only=True))

vae.eval()
loaddata = dataloader(test_data_tr, test_data_te)


n_dict = {20: "nDCG@20", 50: "nDCG@50", 75: "nDCG@75", 100: "nDCG@100"}
r_dict = {20: "Recall@20", 50: "Recall@50", 75: "Recall@75", 100: "Recall@100"}


n_list = defaultdict(list)
r_list = defaultdict(list)

for st_idx in range(0, N_test, batch_size):
    end_idx = min(st_idx + batch_size, N_test)
    X_tr, X_te = loaddata(np.arange(st_idx, end_idx))
   
    with torch.no_grad():
        logits, _,_ = vae(torch.FloatTensor(X_tr).to(device))
    ## move to cpu
    logits = logits.cpu().numpy()
    logits[X_tr.nonzero()] = -np.inf

    for n_key in n_dict.keys():
        n_list[n_key].append(ndcg_at_k(logits, X_te, k=n_key))

    for r_key in r_dict.keys():
        r_list[r_key].append(recall_at_k(logits, X_te, k=r_key))

for n_key in n_dict.keys():
    n_list[n_key] = np.concatenate(n_list[n_key])
for r_key in r_dict.keys():
    r_list[r_key] = np.concatenate(r_list[r_key])

for n_key in sorted(n_dict.keys()):
    print("{:15s} = {:.5f}".format("Test {}".format(n_dict[n_key]), np.mean(n_list[n_key])))
for r_key in sorted(r_dict.keys()):
    print("{:15s} = {:.5f}".format("Test {}".format(r_dict[r_key]), np.mean(r_list[r_key])))