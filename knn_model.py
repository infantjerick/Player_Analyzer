import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

df = pd.read_csv("cleaned_player_performance.csv")

player_df = df.groupby('player_name')[
    [
        'offensive_contribution',
        'creativity_score',
        'defensive_contribution',
        'stamina_score'
    ]
].mean().reset_index()

features = [
    'offensive_contribution',
    'creativity_score',
    'defensive_contribution',
    'stamina_score'
]

X = player_df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

knn = NearestNeighbors(n_neighbors=6)
knn.fit(X_scaled)

def find_similar_players(player_name):

    player_index = player_df[
        player_df['player_name'] == player_name
    ].index[0]

    distances, indices = knn.kneighbors(
        X_scaled[player_index].reshape(1, -1)
    )

    similar = []

    for idx in indices[0][1:]:
        similar.append(
            player_df.iloc[idx]['player_name']
        )

    return similar
joblib.dump(knn, "models/knn_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")