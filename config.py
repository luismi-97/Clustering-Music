from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / 'data' / 'raw'
CACHE_DIR = ROOT / 'data' / 'cache'
OUTPUT_DIR = ROOT / 'outputs'

for d in [DATA_DIR, CACHE_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SPOTIFY_CLIENT_ID = '49379412d8614483a38e305aa945e44a'
SPOTIFY_CLIENT_SECRET = '450eea7771d448e3a310615b5f7441df'

APPLE_TEAM_ID = 'YOUR_TEAM_ID'
APPLE_KEY_ID = 'YOUR_KEY_ID'
APPLE_PRIVATE_KEY_PATH = ROOT / 'secrets' / 'AuthKey.p8'

FEATURES = [
    'tempo', 
    'energy',
    'valence',
    'danceability',
    'acousticness',
    'instrumentalness',
    'loudness',
    'speechiness',
]

K_RANGE = range(2, 15)
KMEANS_INIT = 'k-means++'
KMEANS_N_INIT = 10
K_OVERRIDE = None
KMEANS_MAX_ITER = 300
RANDOM_STATE = 42

DIM_REDUCTION = 'umap'
N_COMPONENTS = 2