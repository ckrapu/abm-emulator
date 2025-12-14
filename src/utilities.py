import json
import numpy as np
import pickle
import scipy

from functools import partial
from itertools import product
from sklearn.gaussian_process.kernels import Matern
from string import ascii_lowercase

Matern52 = partial(Matern, nu=2.5)


def merge_first_two_dims(x):
    first_dims = x.shape[0] * x.shape[1]
    return x.reshape(first_dims, *x.shape[2:])

def outer_nd(vectors):
    '''
    Generalizes np.outer to more than 2 vectors
    '''
    out = 1.
    for i, vec in enumerate(vectors):
        
        # Keep adding extra dims onto vectors
        for j in range(i):
            vec = vec[:,None]
        out = out * vec
        
    return out
    
def mv_einstein(matrices, y):
    '''
    Use Einstein summation convention to iteratively
    contract along secondary axes and implement Kronecker 
    matrix-vector product
    '''
    p = len(matrices)
    
    if p > 13:
        raise ValueError('There aren\'t enough letters in the alphabet for this operation :(')
    
    letter_pairs = [ascii_lowercase[2*i]+ascii_lowercase[2*i+1] for i in range(p)]
    matrix_string = ','.join(letter_pairs)
    vec_in_string, vec_out_string = [''.join(s) for s in zip(*letter_pairs)]
    string_spec = f'{matrix_string},{vec_in_string}->{vec_out_string}'
    
    return np.einsum(string_spec, *matrices, y, optimize='greedy'), string_spec


def _parse_inputs(data, domains, input_scales, input_offsets):
    '''
    Helper function to extract arrays of input coordinates
    for GP modeling.
    '''
    Xms = []
    Xns = []

    if 'space' in domains:
        Xms += [data['space']]
        Xns += [data['space']]
    if 'time' in domains:
        Xms += [data['time'][:, None]]
        Xns += [data['time'][:, None]]    
    if 'process' in domains:
        Xms += [data['process'][data['test_indices']]]
        Xns += [data['process'][data['train_indices']]]
        
    def _standardize(Xs):
        return [X/scale+offset for X, scale, offset in zip(Xs, input_scales, input_offsets)]
        
    Xms = _standardize(Xms)
    Xns = _standardize(Xns)
    
    return Xms, Xns

def predict_cov_diag(Kms, Kns, Kmns, nugget_var):
    '''
    Calculates diagonal elements of predictive covariance matrix
    for new locations, given Kronecker factors.
    '''
    n_domains = len(Kms)
    root_var = nugget_var ** (1./n_domains)
    marginal_cov = [np.prod(tup) for tup in product(*[np.diag(Km) for Km in Kms])]
    cond_cov = [np.prod(tup) for tup in product(*[np.diag(Kmn @ np.linalg.inv(Kn + np.eye(len(Kn))*root_var) @ Kmn.T) for Kmn, Kn in zip(Kmns, Kns)])]
    return nugget_var + np.asarray(marginal_cov) - np.asarray(cond_cov)



def eval_kernels(Xms, Xns, ls, gpvar, nugget_var):
    Kms  = []
    Kmns = []
    Kns  = []
    
    ls     = np.atleast_1d(ls)
    
    n_domains = len(Xms)

    for i in range(n_domains):
        if i == 0:
            var = gpvar
        else:
            var = 1
        kernel_fn = Matern52(length_scale=ls[i])

        Kms  += [kernel_fn(Xms[i], Xms[i])*var]
        Kmns += [kernel_fn(Xms[i], Xns[i])*var]
        Kns  += [kernel_fn(Xns[i], Xns[i])*var]
    return Kms, Kmns, Kns

def predict_mean(Kns, Knms, y, nugget_var, mean, scale, offset, response_map_inv):
    '''
    Generates vector of predictive means.
    '''
    eigen = [scipy.linalg.eigh(K) for K in Kns]
    eigval, eigbasis = zip(*eigen)

    eigbasis_inv = [scipy.linalg.inv(Q).T for Q in eigbasis]
    eigbasis = [Q.T for Q in eigbasis]

    eigval_array      = outer_nd(eigval)
    eigval_array     += nugget_var 
    eigval_array_inv  = 1./ eigval_array

    mu_std, _ =  mv_einstein(eigbasis_inv, y)
    mu_std    =  eigval_array_inv.T * mu_std
    mu_std, _ =  mv_einstein(eigbasis, mu_std)
    mu_std, _ =  mv_einstein(Knms, mu_std)
    
    return response_map_inv((mu_std + mean) * scale + offset), mu_std


def load_trace(json_path, thin_factor=1):
    try:
        with open(json_path, 'r') as infile:
            trace = json.loads(infile.read())
            return trace['posterior']
    except:
        print(f'Loading failed for {json_path}')
        
def thin_along_2nd_axis(dictionary, thin_factor):
    for k,v in dictionary.items():
        if v.ndim > 1:
            dictionary[k] = v[:, ::thin_factor]
    return dictionary

def fix_shapes(x):
    x = np.asarray(x)
    
    if x.ndim == 2:
        new =  x.reshape(x.shape[0]*x.shape[1])
    elif x.ndim == 3:
        new =  x.reshape(x.shape[0]*x.shape[1], x.shape[2])
    else:
        new = x
    return new.squeeze()

def vary_ndims(array, varying_dims, resolution=10):
    '''
    Create new ndarray holding some columns constant
    and equal to the column medians while letting
    others vary in a linear interpolation.
    '''
    _, ncols = array.shape
    mins, medians, maxes = array.min(axis=0), np.median(array,axis=0), array.max(axis=0)
    coord_vectors = [list(np.linspace(mins[d], maxes[d], resolution)) if d in varying_dims else [medians[d]] for d in range(ncols)]
    new_points = np.asarray(list(product(*coord_vectors)))
    return new_points

def load_from_file(path):
    with open(path, 'rb') as src:
        return pickle.load(src)

def open_json(path):
    try:
        with open(path, 'r') as infile:
            return json.loads(infile.read())
    except FileNotFoundError:
        print(f'File {path} not found.')
        return None

def get_from_dict(data_dict, key_list):
    return {key: data_dict.get(key, None) for key in key_list}