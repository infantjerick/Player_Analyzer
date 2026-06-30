import pandas as pd

df = pd.read_csv("cleaned_player_performance.csv")

def get_primary_weakness(row):
    scores = {
        'Attack': row['offensive_contribution'],
        'Creativity': row['creativity_score'],
        'Defense': row['defensive_contribution'],
        'Fitness': row['stamina_score']
    }

    return min(scores, key=scores.get)

df['primary_weakness'] = df.apply(get_primary_weakness, axis=1)
print(df['primary_weakness'].value_counts())
print(df.columns.tolist())