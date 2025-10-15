import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.distributions as dist
import numpy as np
from scipy import sparse
from pyro.distributions.transforms import affine_autoregressive
from einops import rearrange
from copy import deepcopy
from torch.autograd import Variable
from utils.losses import *
from utils.nn import he_init, normal_init, GatedDense, NonLinear
import math


def swish(x):
	return x.mul(torch.sigmoid(x))


def init_linear(m):
	if isinstance(m, nn.Linear):
		nn.init.xavier_uniform_(m.weight)
		nn.init.zeros_(m.bias)


class Codebook(nn.Module):
	def __init__(self, item_num, emb_size, movie_embeddings):
		super(Codebook, self).__init__()
		self.item_embedding = nn.Embedding(item_num, emb_size)
		if movie_embeddings is not None:
			self.item_embedding.weight.data.copy_(movie_embeddings)

	def forward(self, item_id):
		i_embed = self.item_embedding(item_id)
		return i_embed


class VAE_NF(nn.Module):
	def __init__(self, input_dim, hidden_dim, latent_dim, model_type='shallow', posterior_type='vae', prior_type='normal'):
		super(VAE_NF, self).__init__()
		self.model_type = model_type
		self.posterior_type = posterior_type
		self.prior_type = prior_type

		self.encoder = Encoder(input_dim, hidden_dim, latent_dim, model_type, posterior_type)
		self.decoder = Decoder(latent_dim, hidden_dim, input_dim, model_type)
		

		if prior_type == 'normal':
			print('prior_type: Normal')
			self.prior = NormalPrior(latent_dim)
		elif prior_type == 'composition':
			print('prior_type: Composition')
			self.prior = CompositePrior(input_dim, hidden_dim, latent_dim, model_type, posterior_type)
		elif prior_type == 'vamp':
			print('prior_type: Vamp')
			self.prior = VampPrior(input_dim, 1000, 0.05, 0.01, False)
		else:
			raise NotImplementedError("Not implemented")
		
		if model_type == 'hierachical_gated':
			for m in self.modules():
				if isinstance(m, nn.Linear):
					he_init(m)
		elif model_type == 'shallow':
			self.encoder.apply(init_linear)
			self.decoder.apply(init_linear)

	def forward(self, x, dropout_rate=0.0):
		"""
		Args:
			x (batch_size, m)
		Returns:
			logits (batch_size, m)
		"""
		if self.model_type == 'hierachical_gated':
			# encoder: q(z2 | x)
			# encoder: q(z1 | x, z2)
			z1_q, log_q_z1, z2_q, log_q_z2, pre_z2, pre_log_q2 = self.encoder(x, dropout_rate, hierachical_latent=True)
			
			# decoder: p(z1 | z2)
			# decoder: p(x | z1, z2)
			logits, z1_p_mean, z1_p_logvar = self.decoder([z1_q, z2_q])
			
			 # KL
			log_p_z1 = log_gaussian_pdf(z1_q, z1_p_mean, z1_p_logvar)
			# log_p_z2 = self.prior.log_prob(self.encoder, z2_q)
			# KLD = -(log_p_z1 + log_p_z2 - log_q_z1 - log_q_z2).sum(dim=-1).mean()

			log_p_z2 = self.prior.log_prob(self.encoder, pre_z2)
			KLD = -(log_p_z1 - log_q_z1 + log_p_z2 - pre_log_q2).sum(dim=-1).mean()

			z = torch.cat((z1_q, z2_q), 1)
			
		else:
			z, log_q = self.encoder(x, dropout_rate)
			logits = self.decoder(z)

			

			if self.prior_type == 'vamp':
				KLD = (log_q - self.prior.log_prob(self.encoder, z)).sum(dim=-1).mean()
			if self.prior_type == 'composition':
				norm = x.sum(dim=-1)
				KLD = (log_q - self.prior.log_prob(x, z)).sum(dim=-1).mul(norm).mean()
			else:
				KLD = (log_q - self.prior.log_prob(x, z)).sum(dim=-1).mean()

			reconstruction_loss = CELoss(x, logits)
		
		

		return logits, KLD, z


class Decoder(nn.Module):
	def __init__(self, latent_dim, hidden_dim, output_dim, model_type='shallow'):
		super(Decoder, self).__init__()
		self.model_type = model_type
		self.num_layers = 2
		
		if self.model_type == 'hierachical_gated':
			print('model_type: Decoder - hierachical_gated')

			# decoder: p(z1 | z2)
			modules = [NonLinear(latent_dim, hidden_dim, gated=True, activation=nn.Tanh()),]
			for _ in range(0, self.num_layers - 1):
				modules.append(NonLinear(hidden_dim, hidden_dim, gated=True, activation=nn.Tanh()))
			self.p_z1_layers = nn.Sequential(*modules)

			self.p_z1_mean = nn.Linear(hidden_dim, latent_dim)
			self.p_z1_logvar = NonLinear(hidden_dim, latent_dim, activation=nn.Hardtanh(min_val=-12.,max_val=4.))

			# decoder: p(x | z1, z2)
			self.p_x_layers_z1 = nn.Sequential(
				NonLinear(latent_dim, hidden_dim, gated=True, activation=nn.Tanh())
			)
			self.p_x_layers_z2 = nn.Sequential(
				NonLinear(latent_dim, hidden_dim, gated=True, activation=nn.Tanh())
			)

			modules = [NonLinear(2 * hidden_dim, hidden_dim, gated=True, activation=nn.Tanh()),]
			for _ in range(0, self.num_layers - 2):
				modules.append(NonLinear(hidden_dim, hidden_dim, gated=True, activation=nn.Tanh()))
			self.p_x_layers_joint = nn.Sequential(*modules)
			self.p_x_mean = NonLinear(hidden_dim, np.prod(output_dim), activation=nn.Sigmoid())

			# weights initialization
			# for m in self.modules():
			# 	if isinstance(m, nn.Linear):
			# 		he_init(m)
		else:
			print('model_type: Decoder - 1 layer')
			self.fc2 = nn.Linear(latent_dim, output_dim)

	def forward(self, z):
		if self.model_type == 'hierachical_gated':
			# input
			z1, z2 = z[0], z[1]

			# p(z1 | z2)
			h1 = self.p_z1_layers(z2)
			z1_mean = self.p_z1_mean(h1)
			z1_logvar = self.p_z1_logvar(h1)

			# x_mean = p(x|z1,z2)
			z1 = self.p_x_layers_z1(z1)
			z2 = self.p_x_layers_z2(z2)
			h = torch.cat((z1, z2), 1)
			h = self.p_x_layers_joint(h)
			x_mean = self.p_x_mean(h)
			return x_mean, z1_mean, z1_logvar

		else:
			return self.fc2(z)

class Backbone(nn.Module):
	def __init__(self, input_dim, hidden_dim, latent_dim, model_type='shallow'):
		super(Backbone, self).__init__()
		self.model_type = model_type
		if self.model_type == 'shallow':
			print('model_type: Encoder - Shallow_VAE')
			self.fc1 = nn.Linear(input_dim, hidden_dim)	
			self.fc1.apply(init_linear)
		elif self.model_type == 'deeper':
			print('model_type: Encoder - Deeper_VAE')
			self.fc1 = nn.Linear(input_dim, hidden_dim)	
			self.fc2 = nn.Linear(hidden_dim, hidden_dim)
			self.fc3 = nn.Linear(hidden_dim, hidden_dim)
		
		elif self.model_type == 'rec':
			print('model_type: Encoder - RecVAE')
			eps=1e-1
			self.fc1 = nn.Linear(input_dim, hidden_dim)
			self.ln1 = nn.LayerNorm(hidden_dim, eps=eps)
			self.fc2 = nn.Linear(hidden_dim, hidden_dim)
			self.ln2 = nn.LayerNorm(hidden_dim, eps=eps)
			self.fc3 = nn.Linear(hidden_dim, hidden_dim)
			self.ln3 = nn.LayerNorm(hidden_dim, eps=eps)
			self.fc4 = nn.Linear(hidden_dim, hidden_dim)
			self.ln4 = nn.LayerNorm(hidden_dim, eps=eps)
			self.fc5 = nn.Linear(hidden_dim, hidden_dim)
			self.ln5 = nn.LayerNorm(hidden_dim, eps=eps)
		elif self.model_type == 'hierachical_gated':
			print('model_type: Encoder - hierachical_gated')
			self.num_layers = 2
			# encoder: q(z2 | x)
			modules = [nn.Dropout(p=0.5),
					NonLinear(np.prod(input_dim), hidden_dim, gated=True, activation=nn.Tanh()),]
			for _ in range(0, self.num_layers - 1):
				modules.append(NonLinear(hidden_dim, hidden_dim, gated=True, activation=nn.Tanh()))
			self.q_z2_layers = nn.Sequential(*modules)

			self.q_z2_mean = nn.Linear(hidden_dim, latent_dim)
			self.q_z2_logvar = NonLinear(hidden_dim, latent_dim, activation=nn.Hardtanh(min_val=-12.,max_val=4.))

			# encoder: q(z1 | x, z2)
			self.q_z1_layers_x = nn.Sequential(
				nn.Dropout(p=0.5),
				NonLinear(np.prod(input_dim), hidden_dim, gated=True, activation=nn.Tanh())
			)
			self.q_z1_layers_z2 = nn.Sequential(
				NonLinear(latent_dim, hidden_dim, gated=True, activation=nn.Tanh())
			)

			modules = [NonLinear(2 * hidden_dim, hidden_dim, gated=True, activation=nn.Tanh()),]
			for _ in range(0, self.num_layers - 2):
				modules.append(NonLinear(hidden_dim, hidden_dim, gated=True, activation=nn.Tanh()))
			self.q_z1_layers_joint = nn.Sequential(*modules)

			self.q_z1_mean = nn.Linear(hidden_dim, latent_dim)
			self.q_z1_logvar = NonLinear(hidden_dim, latent_dim, activation=nn.Hardtanh(min_val=-12.,max_val=4.))
		else:
			raise NotImplementedError("Not implemented")

		self.fc_mu = nn.Linear(hidden_dim, latent_dim)
		self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

	
		self.nonlinear_f = F.relu

	def forward(self, x):
		if self.model_type == 'shallow':
			h = self.nonlinear_f(self.fc1(x))
			mu, logsigma2 = self.fc_mu(h), self.fc_logvar(h)


		elif self.model_type == 'deeper':
			h1 = self.nonlinear_f(self.fc1(x))
			h2 = self.nonlinear_f(self.fc2(h1))
			h = self.nonlinear_f(self.fc3(h2))
			mu, logsigma2 = self.fc_mu(h), self.fc_logvar(h)


		elif self.model_type == 'rec':
			h1 = self.ln1(swish(self.fc1(x)))
			h2 = self.ln2(swish(self.fc2(h1) + h1))
			h3 = self.ln3(swish(self.fc3(h2) + h1 + h2))
			h4 = self.ln4(swish(self.fc4(h3) + h1 + h2 + h3))
			h = self.ln5(swish(self.fc5(h4) + h1 + h2 + h3 + h4))
			mu, logsigma2 = self.fc_mu(h), self.fc_logvar(h)
		elif self.model_type == 'hierachical_gated':
			
			# step 1: # z2 ~ q(z2 | x)
			x_h2 = self.q_z2_layers(x)
			z2_q_mean = self.q_z2_mean(x_h2)
			z2_q_logvar = self.q_z2_logvar(x_h2)
			return z2_q_mean, z2_q_logvar
		else:
			raise NotImplementedError("Not implemented")
		
		return mu, logsigma2


class Encoder(nn.Module):
	def __init__(self, input_dim, hidden_dim, latent_dim, model_type='shallow', posterior_type='iaf'):
		super(Encoder, self).__init__()
		self.posterior_type = posterior_type
		self.model_type = model_type
		self.backbone = Backbone(input_dim, hidden_dim, latent_dim, model_type)

		self.transforms = None
		self.transforms_hierachy = None
		if self.posterior_type == 'vae':
			print('posterior_type: VAE')
			
			 
		elif self.posterior_type == 'iaf':
			print('posterior_type: IAF')
			if self.model_type == 'hierachical_gated':
				n_iaf = 1
			else:
				n_iaf = 2
			transforms = createTransforms(n_iaf, latent_dim)
			self.transforms = nn.ModuleList(transforms)
			if self.model_type == 'hierachical_gated':
				self.transforms_hierachy = None
				# transforms_hierachy = createTransforms(n_iaf, latent_dim)
				# self.transforms_hierachy = nn.ModuleList(transforms_hierachy)
		else:
			raise NotImplementedError("Not implemented")


	def forward(self, x, dropout_rate, hierachical_latent=False):
		norm = x.pow(2).sum(dim=-1).sqrt()
		x = x / norm[:, None]
		
		if self.model_type == 'hierachical_gated':
			# step 1: # z2 ~ q(z2 | x)
			# x1 = F.dropout(x, p=dropout_rate, training=self.training)
			x_h2 = self.backbone.q_z2_layers(x)
			z2_q_mean = self.backbone.q_z2_mean(x_h2)
			z2_q_logvar = self.backbone.q_z2_logvar(x_h2)
			# z2_q, log_q2 = posteriorKLD(z2_q_mean, z2_q_logvar, self.transforms_hierachy, self.training)
			z2_q, log_q2, pre_z2, pre_log_q2 = posteriorKLD_debug(z2_q_mean, z2_q_logvar, self.transforms_hierachy, self.training)
			if not hierachical_latent:
				return z2_q, log_q2, pre_z2, pre_log_q2
			
			# step 2:  # z1 ~ q(z1 | x, z2)
			# x2 = F.dropout(x, p=dropout_rate, training=self.training)
			x_h1 = self.backbone.q_z1_layers_x(x)
			z2 = self.backbone.q_z1_layers_z2(z2_q)
			h = torch.cat((x_h1, z2), 1)
			h = self.backbone.q_z1_layers_joint(h)
			z1_q_mean = self.backbone.q_z1_mean(h)
			z1_q_logvar = self.backbone.q_z1_logvar(h)

			z1_q, log_q1 = posteriorKLD(z1_q_mean, z1_q_logvar, self.transforms, self.training)
			
			return z1_q, log_q1, z2_q, log_q2, pre_z2, pre_log_q2

			
		else:
			
			x = F.dropout(x, p=dropout_rate, training=self.training)
			mu, logsigma2 = self.backbone(x)
			z, log_q = posteriorKLD(mu, logsigma2, self.transforms, self.training)
			return z, log_q


def posteriorKLD(mu, logsigma2, transforms, training):
	"""
	Return posterior samples and KL Divergence from posterior to prior distribution.
	"""
	z = reparameterize(mu, logsigma2, training)
	log_q = log_gaussian_pdf(z, mu, logsigma2)
	z, J = transform_and_log_prob(z, transforms)
	log_q = log_q - J

	return z, log_q


def posteriorKLD_debug(mu, logsigma2, transforms, training):
	"""
	Return posterior samples and KL Divergence from posterior to prior distribution.
	"""
	pre_z = reparameterize(mu, logsigma2, training)
	pre_log_q = log_gaussian_pdf(pre_z, mu, logsigma2)
	z, J = transform_and_log_prob(pre_z, transforms)
	log_q = pre_log_q - J

	return z, log_q, pre_z, pre_log_q


def reparameterize(mu, logvar, training):
	if training:
		std = torch.exp(0.5*logvar)
		eps = torch.randn_like(std)
		return eps.mul(std).add_(mu)
	else:
		return mu


def createTransforms(n, dim):
	transforms = []
	for _ in range(n):
		transforms += [affine_autoregressive(dim), Reverse(dim)]
	return transforms[:-1] if len(transforms) > 0 else transforms


def transform_and_log_prob(z, transforms):
	u = z
	J = 0.0
	if transforms is not None:
		for transform in transforms:
			x = transform(u)
			if isinstance(transform, Reverse):
				J = J + transform.log_abs_det_jacobian(u, x)
			else:
				J = J + transform._cached_log_scale
			u = x
			# import pdb; pdb.set_trace()


	return u, J

		
class Reverse(nn.Module):
	"""
	reverse = Reverse(5)
	u = torch.rand(10, 5)
	x = reverse.forward(u)
	reverse.inverse(x)
	"""
	def __init__(self, D):
		super(Reverse, self).__init__()
		self.perm = np.arange(D-1, -1, -1)
		self.inv_perm = self.perm

	def forward(self, u):
		return u[:, self.inv_perm]

	def inverse(self, x):
		return x[:, self.perm]
	
	def log_abs_det_jacobian(self, u, x):
		return torch.zeros(x.size(), dtype=x.dtype, device=x.device, layout=x.layout)
	

def log_gaussian_pdf(x, mu, logvar):
	return -0.5*(logvar + np.log(2 * np.pi) + (x - mu).pow(2) / logvar.exp())




class NormalPrior(nn.Module):
	def __init__(self, latent_dim):
		super(NormalPrior, self).__init__()
		
		self.mu_prior = nn.Parameter(torch.Tensor(1, latent_dim), requires_grad=False)
		self.mu_prior.data.fill_(0)
		
		self.logvar_prior = nn.Parameter(torch.Tensor(1, latent_dim), requires_grad=False)
		self.logvar_prior.data.fill_(0)

	def update_prior(self, encoder):
		return 
		
	def log_prob(self, x, z):
		stnd_prior = log_gaussian_pdf(z, self.mu_prior, self.logvar_prior)
		return stnd_prior



class CompositePrior(nn.Module):
	def __init__(self, input_dim, hidden_dim, latent_dim, model_type, posterior_type, mixture_weights=[3/20, 3/4, 1/10]):
		super(CompositePrior, self).__init__()
		self.mixture_weights = mixture_weights
		
		self.mu_prior = nn.Parameter(torch.Tensor(1, latent_dim), requires_grad=False)
		self.mu_prior.data.fill_(0)
		
		self.logvar_prior = nn.Parameter(torch.Tensor(1, latent_dim), requires_grad=False)
		self.logvar_prior.data.fill_(0)
		
		self.logvar_uniform_prior = nn.Parameter(torch.Tensor(1, latent_dim), requires_grad=False)
		self.logvar_uniform_prior.data.fill_(10)
		
		self.encoder_old = Encoder(input_dim, hidden_dim, latent_dim, model_type, posterior_type)
		self.encoder_old.requires_grad_(False)
		
	
	def update_prior(self, encoder):
		self.encoder_old.load_state_dict(deepcopy(encoder.state_dict()))

	def log_prob(self, x, z):
		norm = x.pow(2).sum(dim=-1).sqrt()
		x = x / norm[:, None]
		post_mu, post_logvar = self.encoder_old.backbone(x)
		post_prior = log_gaussian_pdf(z, post_mu, post_logvar)
		stnd_prior = log_gaussian_pdf(z, self.mu_prior, self.logvar_prior)
		unif_prior = log_gaussian_pdf(z, self.mu_prior, self.logvar_uniform_prior)
		
		gaussians = [stnd_prior, post_prior, unif_prior]
		gaussians = [g.add(np.log(w)) for g, w in zip(gaussians, self.mixture_weights)]
		
		density_per_gaussian = torch.stack(gaussians, dim=0)
				
		return torch.logsumexp(density_per_gaussian, dim=0)



class VampPrior(nn.Module):
	def __init__(self, input_dim, number_components, pseudoinputs_mean, pseudoinputs_std, use_training_data_init):
		super(VampPrior, self).__init__()
		
		self.number_components = number_components
		self.pseudoinputs_mean = pseudoinputs_mean
		self.pseudoinputs_std = pseudoinputs_std
		self.use_training_data_init = use_training_data_init
		nonlinearity = nn.Hardtanh(min_val=0.0, max_val=1.0)

		self.means = NonLinear(self.number_components, np.prod(input_dim), bias=False, activation=nonlinearity)

		# init pseudo-inputs
		if self.use_training_data_init:
			self.means.linear.weight.data = self.pseudoinputs_mean
		else:
			normal_init(self.means.linear, self.pseudoinputs_mean, self.pseudoinputs_std)

		# create an idle input for calling pseudo-inputs
		self.idle_input = Variable(torch.eye(self.number_components, self.number_components), requires_grad=False).cuda()
	
	
		
	
	def update_prior(self, encoder):
		return

	def log_prob(self, encoder, z):
		# vamp prior
		# z2 - MB x M
		C = self.number_components

		# calculate params
		X = self.means(self.idle_input)

		# calculate params for given data
		X = F.dropout(X, p=0.5, training=True)
		mean, logvar = encoder.backbone(X)

		# expand z
		z_expand = z.unsqueeze(1)
		means = mean.unsqueeze(0)
		logvars = logvar.unsqueeze(0)
	
		log_probs_per_dim = log_gaussian_pdf(z_expand, means, logvars)
		log_mixture_weight = -torch.log(torch.tensor(C, dtype=log_probs_per_dim.dtype))

		log_weighted_probs = log_probs_per_dim + log_mixture_weight
		
		# Apply log-sum-exp across components (dimension 1)
		log_prob_per_dim = torch.logsumexp(log_weighted_probs, dim=1)
		
		return log_prob_per_dim