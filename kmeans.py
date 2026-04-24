import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from config import K_RANGE, K_OVERRIDE, KMEANS_INIT, KMEANS_N_INIT, KMEANS_MAX_ITER, RANDOM_STATE, OUTPUT_DIR

def k_range(X):
    results = {}
    print(f'\n[clustering] | Evaluating list in {list(K_RANGE)}')

    for k in K_RANGE:
        km = KMeans(
            n_clusters= k,
            init= KMEANS_INIT,
            n_init= KMEANS_N_INIT,
            max_iter= KMEANS_MAX_ITER,
            random_state= RANDOM_STATE,
        )
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels) if k > 1 else 0.0
        results[k] = {'inertia': km.inertia_, 'silhouette': sil}
        print(f'k = {km:2d} | inertia = {km.inertia_:.1f} | silhouette = {sil:.4f}')
    
    return results

def best_k(results):
    best_k = max(results, key= lambda k: results[k]['silhouette'])
    print(f'\n[clustering] | Best k = {best_k}, silhouette = {results[best_k]['silhouette']:.4f}')
    return best_k

def plot_k(results, save = True):
    ks = list(results.keys())
    inertias = [results[k]['inertia'] for k in ks]
    silhouettes = [results[k]['silhouette'] for k in ks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize = (12, 4))

    ax1.plot(ks, inertias, 'o-', color = '#e74c3c')
    ax2.plot(ks, silhouettes, 'o-', color = '#2ecc71')
    ax1.set_title('Inertias')
    ax2.set_title('Silhouettes')
    ax1.set_xlabel('k'); ax1.set_ylabel('Inertia')
    ax2.set_xlabel('k'); ax2.set_ylabel('Silhouette')

    plt.tight_layout

    if save:
        path = OUTPUT_DIR / 'k_selection.png'
        plt.savefig(fig, dpi=150)
        print(f'\n[clustering] | Saved k-selection plot -> {path}')
    
    plt.show()

def fit_kmeans(X, k):
    km = KMeans(
        n_clusters= k, 
        init= KMEANS_INIT,
        n_init= KMEANS_N_INIT,
        max_iter= KMEANS_MAX_ITER, 
        random_state= RANDOM_STATE,
    )

    km.fit(X)
    print(f'\n[clustering] | Fitted k-means with k = {k}. Inertia = {km.inertia_:.1f}')
    return km

def assign_clusters(df, X, km):
    df = df.copy()
    df['cluster'] = km.predict(X)
    for c in range(km.n_clusters):
        n = (df['cluster'] == c).sum()
        print(f'Cluster {c} : {n} tracks')
    return df

def run_clustering(df, X, plot= True):
    if K_OVERRIDE is not None:
        k = K_OVERRIDE
        print(f'\n[clustering] | Using K_OVERRIDE = {k}')
    else:
        results = k_range(X)
        if plot:
            plot_k(results)
        k = best_k(results)

    km = fit_kmeans(X, k)
    df = assign_clusters(df, X, km)
    return df, km