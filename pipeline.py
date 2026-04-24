import pandas as pd
import argparse
from pathlib import Path

from ingest import load_library, filter_favourites, convert_dataframe
from enrich import enrich_df
from preprocess import full_preprocess
from kmeans import run_clustering
from plot import plot_clusters, plot_clusters_profiles
from config import OUTPUT_DIR, K_OVERRIDE
import config

def parse_args():
    p = argparse.ArgumentParser(description='Cluster your Apple Music favourites')
    p.add_argument('--library', required=True, help='Path to library.xml')
    p.add_argument('--strategy', default='loved', 
                   choices=['loved', 'rated', 'played', 'all'],
                   help= 'How to define favourite tracks (default: loved)')
    p.add_argument('--k', default='auto', help='Number of clusters, or auto to select automatically')
    p.add_argument('--no-enrich', action='store_true',
                   help= 'Skip spotify enrichment (use if already cached)')
    p.add_argument('--no-plot', action='store_true', 
                   help='Skip all visualisations')
    
    return p.parse_args()

def main():
    args = parse_args()

    if args.k != 'auto':
        config.K_OVERRIDE = int(args.k)

    print(f'\n------------- INGEST -------------')
    tracks = load_library(args.library)
    favourites = filter_favourites(tracks, filter_by=args.strategy)
    df = convert_dataframe(favourites)

    if not args.no_enrich:
        print(f'\n------------- ENRICH -------------')
        df = enrich_df(df)
        df.to_csv(OUTPUT_DIR / 'enriched_tracks.csv', index=False)
        print(f'Saved enriched data -> {OUTPUT_DIR / 'enriched_tracks.csv'}')
    else:
        cached = OUTPUT_DIR / 'enriched_tracks.csv'
        if cached.exists():
            df = pd.read_csv(cached)
            print(f'Loaded cached enriched data from {cached}')
        else:
            raise FileNotFoundError(f'No cached enriched data found.')
    
    print(f'\n------------- PREPROCESS -------------')
    df, X, scaler = full_preprocess(df)

    print(f'\n------------- CLUSTER -------------')
    df, km = run_clustering(df, X, plot=not args.no_plot)
    df.to_csv(OUTPUT_DIR / 'clustered_tracks.csv', index=False)
    print(f'Saved clustered data -> {OUTPUT_DIR / 'clustered_tracks.csv'}')

    if not args.no_plot:
        print(f'\n------------- VISUALIZE -------------')
        plot_clusters(df, X, km)
        plot_clusters_profiles(df, km)

    print(f'Pipeline completed :)')
    return df, km

if __name__ == '__main__':
    main()