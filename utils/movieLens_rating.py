import os
from utils.util import *
import argparse


parser = argparse.ArgumentParser(description="")
parser.add_argument("-root", default="/home/sagemaker-user/STORE_PIAVAE")
args = parser.parse_args()

root      = args.root
data_dir  = "{}/data/ml-20m".format(root)
pro_dir = os.path.join(data_dir, 'preprocess_rating')
if not os.path.exists(pro_dir):
    os.makedirs(pro_dir)

# np.random.seed(98765)
np.random.seed(3)
n_heldout_users = 10000

raw_data = pd.read_csv(os.path.join(data_dir, 'ratings.csv'), header=0)

raw_data['value'] = raw_data['rating']
filtered_raw_data = raw_data[raw_data.rating > 3.5]
## only keep users who have watched at least 5 movies
filtered_raw_data, user_activity, item_popularity = filter_triplets(filtered_raw_data, min_uc=5)
num_users = user_activity.shape[0]
num_items = item_popularity.shape[0]
sparsity = 1. * filtered_raw_data.shape[0] / (num_users * num_items)
print("watching events: {0:}, users: {1:}, items: {2:}, sparsity: {3:.3f}%".format(filtered_raw_data.shape[0],
                                                                                   num_users,
                                                                                   num_items,
                                                                                   sparsity * 100))

unique_uid = user_activity.index
idx_perm = np.random.permutation(unique_uid.size)
unique_uid = unique_uid[idx_perm]



n_users = unique_uid.size
tr_users = unique_uid[:(n_users - n_heldout_users * 2)]
vd_users = unique_uid[(n_users - n_heldout_users * 2):(n_users - n_heldout_users)]
te_users = unique_uid[(n_users - n_heldout_users):]

train_plays = raw_data.loc[raw_data.userId.isin(tr_users)]
## The movies watched by the training users compose of the complete (item) set.
unique_sid = pd.unique(train_plays['movieId'])
print("Number of users:{}, items: {}".format(n_users, len(unique_sid)))
np.savetxt(os.path.join(pro_dir, 'unique_sid.txt'), unique_sid, fmt='%d')

vad_plays = raw_data.loc[raw_data.userId.isin(vd_users)]
## the movies watched by users in validation must be a subset of the complete set.
vad_plays = vad_plays.loc[vad_plays.movieId.isin(unique_sid)]
vad_plays_P = vad_plays[vad_plays.rating > 3.5]
vad_plays_N = vad_plays[vad_plays.rating <= 3.5]

vad_plays_tr_P, vad_plays_te_P = split_train_test_proportion(vad_plays_P)
vad_plays_tr_N, vad_plays_te_N = split_train_test_proportion(vad_plays_N)

vad_plays_tr = pd.concat([vad_plays_tr_P, vad_plays_tr_N], ignore_index=True)
vad_plays_te = pd.concat([vad_plays_te_P, vad_plays_te_N], ignore_index=True)

test_plays = raw_data.loc[raw_data.userId.isin(te_users)]
## the movies watched by users in testing dataset must be a subset of the complete set.
test_plays = test_plays.loc[test_plays.movieId.isin(unique_sid)]

test_plays_P = test_plays[test_plays.rating > 3.5]
test_plays_N = test_plays[test_plays.rating <= 3.5]

test_plays_tr_P, test_plays_te_P = split_train_test_proportion(test_plays_P)
test_plays_tr_N, test_plays_te_N = split_train_test_proportion(test_plays_N)

test_plays_tr = pd.concat([test_plays_tr_P, test_plays_tr_N], ignore_index=True)
test_plays_te = pd.concat([test_plays_te_P, test_plays_te_N], ignore_index=True)

## re-numbering the users (items) from 1 to n (m).
movie2id = dict((sid, i) for (i, sid) in enumerate(unique_sid))
user2id = dict((pid, i) for (i, pid) in enumerate(unique_uid))

def numerize(df, movie2id, user2id):
    uid = list(map(lambda x: user2id[x], df['userId']))
    sid = list(map(lambda x: movie2id[x], df['movieId']))
    return pd.DataFrame(data={'uid': uid, 'sid': sid}, columns=['uid', 'sid'])

def numerize_with_value(df, movie2id, user2id):
    uid = list(map(lambda x: user2id[x], df['userId']))
    sid = list(map(lambda x: movie2id[x], df['movieId']))
    weight = df['value'].tolist()  # Include the existing value column
    
    return pd.DataFrame(data={'uid': uid, 'sid': sid, 'weight': weight}, 
                       columns=['uid', 'sid', 'weight'])


## saving training, validation and test data.
train_data = numerize_with_value(train_plays, movie2id, user2id)
train_data.to_csv(os.path.join(pro_dir, 'train.csv'), index=False)

vad_data_tr = numerize_with_value(vad_plays_tr, movie2id, user2id)
vad_data_tr.to_csv(os.path.join(pro_dir, 'validation_tr.csv'), index=False)
vad_data_te = numerize_with_value(vad_plays_te, movie2id, user2id)
vad_data_te.to_csv(os.path.join(pro_dir, 'validation_te.csv'), index=False)

test_data_tr = numerize_with_value(test_plays_tr, movie2id, user2id)
test_data_tr.to_csv(os.path.join(pro_dir, 'test_tr.csv'), index=False)
test_data_te = numerize_with_value(test_plays_te, movie2id, user2id)
test_data_te.to_csv(os.path.join(pro_dir, 'test_te.csv'), index=False)

