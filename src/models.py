import numpy as np

from pipeline import SEED


def euclidean_distance(X_train, X_val):
    result=np.zeros((X_val.shape[0], X_train.shape[0]))
    for i in range(X_val.shape[0]):
        diff=X_val[i] - X_train
        result[i]=np.sqrt((diff ** 2).sum(axis=1))
    return result


def manhattan_distance(X_train, X_val):
    result=np.zeros((X_val.shape[0], X_train.shape[0]))
    for i in range(X_val.shape[0]):
        diff=X_val[i] - X_train
        result[i]=np.abs(diff).sum(axis=1)
    return result


def knn_predict(X_train, y_train, X_val, dist_fn, k, threshold=0.5):
    dists=dist_fn(X_train, X_val)
    sorted_idx=np.argsort(dists, axis=1, kind="mergesort")[:, :k]
    vote_share=np.mean(y_train[sorted_idx], axis=1)

    if np.isclose(threshold, 0.5):
        preds=(vote_share > 0.5).astype(int)
        tied=np.isclose(vote_share, 0.5)
        for i in np.where(tied)[0]:
            nbr_idx=sorted_idx[i]
            nbr_dists=dists[i, nbr_idx]
            nbr_y=y_train[nbr_idx]
            d_pos, d_neg=nbr_dists[nbr_y==1], nbr_dists[nbr_y==0]
            if len(d_pos)==0 or len(d_neg)==0 or np.isclose(np.mean(d_pos), np.mean(d_neg)):
                preds[i]=1
            else:
                preds[i]=1 if np.mean(d_pos) < np.mean(d_neg) else 0
    else:
        preds=(vote_share >= threshold - 1e-12).astype(int)
    return preds, vote_share


def relu(z):
    return np.maximum(0.0, z)


def leaky_relu(z, alpha=0.1):
    return np.where(z >= 0.0, z, alpha * z)


def softsign(z):
    return z / (1.0 + np.abs(z))


def tanh(z):
    z=np.clip(z, -500.0, 500.0)
    return (np.exp(z) - np.exp(-z)) / (np.exp(z) + np.exp(-z))


def sigmoid(z):
    z=np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))


def step(z):
    return (z >= 0).astype(np.float64)


def linear(z):
    return z


def step_grad(f_pred):
    return np.ones_like(f_pred)


def error_rate(y, f_pred):
    return float(np.mean(f_pred != y))


def mse_loss(y, f_pred):
    return 0.5 * np.mean((f_pred - y) ** 2)


def bce_loss(y, f_pred):
    eps=1e-15
    p=np.clip(f_pred, eps, 1.0 - eps)
    return -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def mse_grad(y, f_pred):
    return (f_pred - y) / len(y)


def bce_grad(y, f_pred):
    p=np.clip(f_pred, 1e-15, 1.0 - 1e-15)
    return ((p - y) / (p * (1.0 - p))) / len(y)


def sigmoid_grad(z, f_pred):
    return f_pred * (1.0 - f_pred)


def tanh_grad(z, f_pred):
    return 1 - (f_pred ** 2)


def softsign_grad(z, f_pred):
    return 1.0 / ((1.0 + np.abs(z)) ** 2)


def linear_grad(z, f_pred):
    return np.ones_like(z)


def relu_grad(z, f_pred):
    return (z > 0.0).astype(np.float64)


def leaky_relu_grad(z, f_pred, alpha=0.1):
    return np.where(z >= 0, 1, alpha)


def forward_linear(X, w, b, activation):
    z=np.dot(X, w) + b
    a=activation(z)
    return z, a


def backward_linear(X, y, z, f_pred, loss_grad, act_grad):
    if loss_grad is bce_grad and act_grad is sigmoid_grad:
        delta=(f_pred - y) / len(y)
    else:
        dL_da=loss_grad(y, f_pred)
        da_dz=act_grad(z, f_pred)
        delta=dL_da * da_dz

    dw=X.T @ delta
    db=float(np.sum(delta))
    return dw, db


def train_linear(X, y, activation, loss_function, loss_grad, act_grad, lr=0.1, epochs=500, X_val=None, y_val=None, seed=SEED):
    rng=np.random.default_rng(seed)
    w=rng.normal(0.0, 0.01, size=X.shape[1])
    b=0.0
    losses=[]
    val_losses=[]

    for _ in range(epochs):
        z, f_pred=forward_linear(X, w, b, activation)
        loss=loss_function(y, f_pred)
        losses.append(loss)
        if X_val is not None and y_val is not None:
            _, val_pred=forward_linear(X_val, w, b, activation)
            val_losses.append(loss_function(y_val, val_pred))
        dw, db=backward_linear(X, y, z, f_pred, loss_grad, act_grad)
        w=w - lr * dw
        b=b - lr * db

    if X_val is not None and y_val is not None:
        return w, b, losses, val_losses
    return w, b, losses


def train_step(X, y, lr=0.01, epochs=500, seed=SEED):
    rng=np.random.default_rng(seed)
    w=np.zeros(X.shape[1])
    b=0.0
    losses=[]
    for _ in range(epochs):
        for i in rng.permutation(len(y)):
            z=np.dot(X[i], w) + b
            a=1.0 if z >= 0 else 0.0
            mistake=y[i] - a
            w=w + lr * mistake * X[i]
            b=b + lr * mistake
        preds=step(np.dot(X, w) + b)
        losses.append(np.mean(preds != y))
    return w, b, losses
