import pandas as pd
import random

# Load both datasets
sentence_df = pd.read_csv('Sentence_Level_final_dataset_expanded.csv')
negative_df = pd.read_csv('negative.csv')

# Randomly sample 200 negative sentences
negative_sample = negative_df.sample(n=200, random_state=42)

# Create new entries with proper format
new_entries = pd.DataFrame({
    'sentence_id': [f'v{i}' for i in range(213, 413)],  # v213 to v412
    'sentence': negative_sample['tweets'].values,
    'label': [1] * 200  # Label as vulgar/negative
})

# Combine and save
final_df = pd.concat([sentence_df, new_entries], ignore_index=True)
final_df.to_csv('Sentence_Level_final_dataset_expanded.csv', index=False)

print(f"Added 200 random negative sentences (IDs: v213-v412)")
print("New dataset saved as: Sentence_Level_final_dataset_expanded.csv")