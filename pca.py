# -------------------------------------------------------------------------
# AUTHOR: Tony Gonzalez
# FILENAME: pca.py
# SPECIFICATION: Applies PCA to the heart disease dataset and finds the feature with the highest PC1 variance
# FOR: CS 4440 (Data Mining) - Assignment #2
# TIME SPENT: 45 mins
# -----------------------------------------------------------*/

#importing some Python libraries
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('heart_disease_dataset.csv')

num_features = df.shape[1]

pc1_variances = []
removed_features = []

for i in range(num_features):
    reduced_data = df.drop(df.columns[i], axis=1)
    
    scaler_reduced = StandardScaler()
    scaled_reduced_data = scaler_reduced.fit_transform(reduced_data)

    pca = PCA(n_components=1)
    pca.fit(scaled_reduced_data)

    pc1_variance = pca.explained_variance_ratio_[0]
    removed_feature = df.columns[i]
    
    pc1_variances.append(pc1_variance)
    removed_features.append(removed_feature)
    
    print(f"PC1 variance: {pc1_variance:.4f} when removing {removed_feature}")

max_variance = max(pc1_variances)
max_index = pc1_variances.index(max_variance)
feature_with_max_variance = removed_features[max_index]

print(f"\nHighest PC1 variance found: {max_variance:.4f} when removing {feature_with_max_variance}")
