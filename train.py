import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import os, argparse, time
from scipy import sparse
from model import VAE_NF, Codebook
from utils.losses import CELoss, implicit_slim, MMDLoss, getSinkhornLoss, MaskL2Loss
from utils.util import dataloader, load_train_data, load_tr_te_data, ndcg_at_k, fix_random_seed
from train_utils import run_epoch, evaluate
import random
from utils.optimizer import AdamNormGrad


parser = argparse.ArgumentParser(description="")

# Dataset
parser.add_argument("-root", default="/home/long/PIAVAE")
parser.add_argument("-dataset", default="ml-20m")

# Model Definition
parser.add_argument("-posterior_type", type=str, default='vae', help='iaf, vae')
parser.add_argument("-prior_type", type=str, default='normal', help='normal, vamp, composition')
parser.add_argument("-model_type", type=str, default='shallow', help='shallow, deeper, rec')
parser.add_argument("-latent_dim", type=int, default=200)
parser.add_argument("-hidden_dim", type=int, default=600)

# Training Strategy
parser.add_argument("-n_epochs", type=int, default=400)
parser.add_argument('-lr', type=float, default=5e-4)
parser.add_argument("-batch_size", type=int, default=500)
parser.add_argument("-samples_perc_per_epoch", type=float, default=1)

# Personal Item Alignemnt
parser.add_argument("-lambda_alignment", type=float, default=8.0)
parser.add_argument("-rho", type=float, default=5)
parser.add_argument("-lambda_scale", type=float, default=2.0)

parser.add_argument('-alternative_training', default=False, action="store_true")
parser.add_argument('-encoder_step', type=int, default=3)
parser.add_argument('-decoder_step', type=int, default=1)

# metric nCDG@K
parser.add_argument('-test_K', type=int, default=100)

# Random seed
parser.add_argument("-seed", type=int, default=3)

args = parser.parse_args()

dataset   = args.dataset
root      = args.root
data_dir  = "{}/data/{}".format(root, dataset)
chkpt_dir = "{}/checkpoints/{}".format(root, dataset)
pro_dir = os.path.join(data_dir, 'preprocess')
if not os.path.isdir(chkpt_dir):
	os.makedirs(chkpt_dir)

use_cuda = True
device = torch.device("cuda:0" if use_cuda and torch.cuda.is_available() else "cpu")
print(device)


fix_random_seed(args.seed)

################################################################################


unique_sid = np.genfromtxt(os.path.join(pro_dir, 'unique_sid.txt'), dtype='str')
n_items = len(unique_sid)

train_data = load_train_data(os.path.join(pro_dir, 'train.csv'), n_items)

vald_data_tr, vald_data_te = load_tr_te_data(os.path.join(pro_dir, 'validation_tr.csv'),
											 os.path.join(pro_dir, 'validation_te.csv'),
											 n_items)

N = train_data.shape[0]
N_vald = vald_data_tr.shape[0]
batch_size_vald = 2000

print("------------------------------------------------")
print("Number of training users: ", N)
print("Number of validation users: ", N_vald)
print("Number of items: ", n_items)
print("Number of Samples per training epoch: {} - ratio {}".format(args.samples_perc_per_epoch * N, args.samples_perc_per_epoch))
print("Train batch-size: ", args.batch_size)
print("------------------------------------------------")

print("------------------------------------------------")

print('Personal Item Alignment: ', args.lambda_alignment > 0)
rho = args.rho
lambda_scale = args.lambda_scale
lambda_alignment = args.lambda_alignment
if lambda_alignment > 0:
	# support alignment with more flexible posterior
	args.posterior_type = 'iaf'
if args.prior_type == 'composition':
	# iaf is not comparative with composition prior
	args.posterior_type = 'vae'


print('alternative_training: ', args.alternative_training)
print("------------------------------------------------")

print("------------------------------------------------")

# Follow the setting of MultiVAE
total_anneal_steps = 200000
anneal_cap_table = {'ml-20m': 0.3, 'netflix': 0.1, 'MSD': 0.1}
warmup_table = {'ml-20m': 10, 'netflix': 2, 'MSD': 1}
anneal_cap = anneal_cap_table[dataset]
warmup_epoch = warmup_table[dataset]


vae = VAE_NF(input_dim=n_items, hidden_dim=args.hidden_dim, latent_dim=args.latent_dim,
			model_type=args.model_type, posterior_type=args.posterior_type, prior_type=args.prior_type).to(device)


model_name = 'RX{}_{}_{}'.format(args.model_type, args.posterior_type, args.prior_type)
if args.alternative_training:
	model_name += '_alternative_training'

model_name += "_A_{}_S_{}_rho_{}_{}_lr_{}_bs_{}_seed_{}.pt".format(lambda_alignment, lambda_scale, rho, args.n_epochs, args.lr, args.batch_size, args.seed)
print('Model save path: ', os.path.join(chkpt_dir, model_name))
print("------------------------------------------------")

encoder_optimizer = torch.optim.Adam(list(vae.encoder.parameters()), lr=args.lr)
decoder_optimizer = torch.optim.Adam(list(vae.decoder.parameters()), lr=args.lr)

if args.model_type == 'hierachical_gated':
	item_codebook = Codebook(n_items, 2 * args.latent_dim, None).to(device)
else:
	item_codebook = Codebook(n_items, args.latent_dim, None).to(device)
item_optimizer = torch.optim.Adam(list(item_codebook.parameters()), lr=args.lr)

print(item_optimizer)
print('anneal_cap: ', anneal_cap)
print("------------------------------------------------")

loaddata_train = dataloader(train_data)
loaddata_valad = dataloader(vald_data_tr, vald_data_te)

print("Start training...")
best_ndcg = -np.inf
swa_best_ndcg = -np.inf
update_count = 0
tic = time.time()

learning_kwargs = {
	'model': vae,
	'embeddings': item_codebook,
	'load_data': train_data,
	'samples_perc_per_epoch': args.samples_perc_per_epoch,
	'batch_size': args.batch_size,
	'anneal_cap': anneal_cap,
	'total_anneal_steps': total_anneal_steps,
	'warmup_epoch': warmup_epoch,
	'device': device,
}

anchor_epoch = warmup_epoch
print('anchor_epoch: ', anchor_epoch)
idx = np.arange(N)
for epoch in range(args.n_epochs):

	if epoch > anchor_epoch + rho:
		anchor_epoch = epoch
		lambda_alignment = lambda_alignment * lambda_scale
		print('Current lambda: ', lambda_alignment, anchor_epoch)

	if not args.alternative_training:
		tmp_update_count = run_epoch(opts=[item_optimizer, encoder_optimizer, decoder_optimizer],
			lambda_alignment=lambda_alignment, current_epoch=epoch, update_count=update_count, dropout_rate=0.5, **learning_kwargs)
	
	else:
		for _ in range(args.encoder_step):
			_ = run_epoch(opts=[item_optimizer, encoder_optimizer],
			lambda_alignment=lambda_alignment, current_epoch=epoch, update_count=update_count, dropout_rate=0.5, **learning_kwargs)

		vae.prior.update_prior(vae.encoder)
		
		for _ in range(args.decoder_step):
			tmp_update_count = run_epoch(opts=[decoder_optimizer],
			lambda_alignment=lambda_alignment, current_epoch=epoch, update_count=update_count, dropout_rate=0.0, **learning_kwargs)

	update_count = tmp_update_count

	ndcg = evaluate(vae, device, N_vald, loaddata_valad, batch_size_vald, args.test_K)


	if ndcg > best_ndcg:
		torch.save(vae.state_dict(), os.path.join(chkpt_dir, model_name))
		best_ndcg = ndcg
		anchor_epoch = max(anchor_epoch, epoch)


	print('Epoch {}: Best NDCG:{:.5f}, Current NDCG:{:.5f}'.format(epoch, best_ndcg, ndcg))
print("{} minutes passed".format((time.time() - tic) / 60.))
