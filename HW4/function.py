import csv
import numpy as np
from matplotlib import pyplot as plt

def load_data(filepath):
    """
    Input: A string, representing the path to the file to be read.
    Output: A list, where each element is a dictionary representing one row of the file.
    """
    data = []
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append(dict(row))
    return data

def calc_features(row):
    """
    Input: A dictionary representing one country.
    Output: A NumPy array of shape (9,) and dtype float64.
    """
    features = [
        float(row['child_mort']),
        float(row['exports']),
        float(row['health']),
        float(row['imports']),
        float(row['income']),
        float(row['inflation']),
        float(row['life_expec']),
        float(row['total_fer']),
        float(row['gdpp'])
    ]
    return np.array(features, dtype=np.float64)

def hac(features, linkage_type):
    """
    Input:
        features: A list of NumPy arrays of shape (9, )
        linkage_type: A string "complete" or "single"
    Output:
        Z: A NumPy array of shape (n-1) x 4
    """
    features = np.array(features)
    n = len(features)
    Z = np.zeros((n - 1, 4))
    
    cluster_sizes = {i: 1 for i in range(n)}
    
    # Size (2n-1) x (2n-1) covers all possible cluster indices
    dist_matrix = np.full((2 * n - 1, 2 * n - 1), np.inf)
    
    # Compute initial distances between original data points
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(features[i] - features[j])
            dist_matrix[i, j] = dist
            dist_matrix[j, i] = dist
            
    active_clusters = list(range(n))
    
    for k in range(n - 1):
        # Find min distance pair
        current_min_dist = np.inf
        best_i = -1
        best_j = -1
        
        active_clusters.sort()
        
        for i_idx in range(len(active_clusters)):
            u = active_clusters[i_idx]
            for j_idx in range(i_idx + 1, len(active_clusters)):
                v = active_clusters[j_idx]
                
                d = dist_matrix[u, v]
                
                if d < current_min_dist:
                    current_min_dist = d
                    best_i = u
                    best_j = v
        
        # Merge best_i and best_j
        new_cluster_idx = n + k
        
        Z[k, 0] = best_i
        Z[k, 1] = best_j
        Z[k, 2] = current_min_dist
        Z[k, 3] = cluster_sizes[best_i] + cluster_sizes[best_j]
        
        cluster_sizes[new_cluster_idx] = Z[k, 3]
        
        # Update distances from new cluster to all other active clusters
        for other in active_clusters:
            if other != best_i and other != best_j:
                d1 = dist_matrix[best_i, other]
                d2 = dist_matrix[best_j, other]
                
                if linkage_type == 'single':
                    new_dist = min(d1, d2)
                elif linkage_type == 'complete':
                    new_dist = max(d1, d2)
                else:
                    # Should not happen given constraints, but good practice
                    new_dist = max(d1, d2) 
                
                dist_matrix[new_cluster_idx, other] = new_dist
                dist_matrix[other, new_cluster_idx] = new_dist
        
        # Update active clusters
        active_clusters.remove(best_i)
        active_clusters.remove(best_j)
        active_clusters.append(new_cluster_idx)
        
    return Z

def fig_hac(Z, names):
    """
    Input:
        Z: A NumPy array output from hac
        names: A list of string names corresponding to country names
    Output:
        fig: A matplotlib figure with a graph that visualizes hierarchical clustering.
    """
    import scipy.cluster.hierarchy as sch
    
    fig = plt.figure()
    sch.dendrogram(Z, labels=names, leaf_rotation=90)
    fig.tight_layout()
    return fig

def normalize_features(features):
    """
    Input:
        features: A list of NumPy arrays of shape (9, )
    Output:
        normalized_features: A list of NumPy arrays of shape (9, ) with normalized values
    """
    features_array = np.array(features)
    
    # Calculate mean and std for each column (feature)
    means = np.mean(features_array, axis=0)
    stds = np.std(features_array, axis=0)
    
    # Normalize features
    normalized_array = (features_array - means) / stds
    
    # Return as a list of NumPy arrays
    return [row for row in normalized_array]

def kmeans(features, k, max_iter=100, tol=1e-4):
    """
    Input:
        features: A list of NumPy arrays of shape (9, )
        k: An integer representing the number of clusters to create.
        max_iter: Maximum number of iterations (default=100).
        tol: Convergence tolerance (default=1e-4).
    Output: A tuple containing:
        labels: A NumPy array of shape (n, ) containing cluster assignments for each data point
        centers: A NumPy array of shape (k, 9) containing the final cluster centers
        total_distortion: A float representing the sum of squared distances
        num_iterations: An integer representing the number of iterations until convergence
    """
    features_array = np.array(features)
    n = len(features_array)
    
    # 1. Initialization
    initial_indices = np.random.choice(n, k, replace=False)
    centers = features_array[initial_indices].copy()
    
    labels = np.zeros(n, dtype=int)
    num_iterations = 0
    
    for i in range(max_iter):
        num_iterations += 1
        
        # 2. Assignment Step
        # distances shape: (n, k)
        distances = np.linalg.norm(features_array[:, np.newaxis] - centers, axis=2)
        
        # Assign to nearest center
        new_labels = np.argmin(distances, axis=1)
        
        # 3. Update Step
        new_centers = np.zeros((k, features_array.shape[1]))
        for j in range(k):
            # Points assigned to cluster j
            points_in_cluster = features_array[new_labels == j]
            if len(points_in_cluster) > 0:
                new_centers[j] = np.mean(points_in_cluster, axis=0)
            else:
                # Handle empty cluster if necessary, although usually rare
                # If a cluster is empty, we just keep its old center
                new_centers[j] = centers[j]
                
        # 4. Convergence Check
        center_shift = np.sum(np.linalg.norm(centers - new_centers, axis=1))
        
        centers = new_centers
        labels = new_labels
        
        # 5. Termination
        if center_shift < tol:
            break
            
    # 6. Return Values

    # sum of squared distances from each point to its assigned cluster center
    total_distortion = 0.0
    for i in range(n):
        total_distortion += np.sum((features_array[i] - centers[labels[i]]) ** 2)
        
    return labels, centers, total_distortion, num_iterations

def worldmap_hac(Z, names, K_clusters):
    import geopandas
    # Use 10m high-resolution dataset for complete coverage (167/167 countries)
    world = geopandas.read_file('https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_0_countries.zip')

    # Use NAME_LONG field for best country name matching
    world['name'] = world['NAME_LONG'].str.strip()
    names = [name.strip() for name in names]

    world['cluster'] = np.nan

    n = len(names)
    clusters = {j: [j] for j in range(n)}

    for step in range(n-K_clusters):
        cluster1 = Z[step][0]
        cluster2 = Z[step][1]

        # Create new cluster id as n + step
        new_cluster_id = n + step

        # Merge clusters
        clusters[new_cluster_id] = clusters.pop(cluster1) + clusters.pop(cluster2)

    # Assign cluster labels to countries in the world dataset
    for i, value in enumerate(clusters.values()):
        for val in value:
            world.loc[world['name'] == names[val], 'cluster'] = i

    # Plot the map
    fig, ax = plt.subplots(figsize=(15, 10))
    world.plot(column='cluster', ax=ax, legend=True, cmap='tab10',
               missing_kwds={"color": "lightgrey", "label": "Other countries"})
    ax.set_title(f'Hierarchical Clustering (Complete Linkage)\nk={K_clusters} clusters', fontsize=16)
    ax.axis('off')
    plt.tight_layout()
    plt.show()


def kmeans_world_map(features, names, k, num_runs=10):
    """
    Run k-means multiple times and visualize best result on a world map.

    Parameters:
    -----------
    features : list of np.array
        Normalized feature vectors
    names : list of str
        Country names
    k : int
        Number of clusters
    num_runs : int
        Number of times to run k-means (default: 10)
    """
    # Run k-means multiple times to find best clustering
    best_distortion = float('inf')
    best_labels = None

    print(f"Running k-means {num_runs} times with k={k}...")
    for run in range(num_runs):
        np.random.seed(run)
        labels, centers, distortion, iters = kmeans(features, k=k)
        print(f"  Run {run+1}: distortion = {distortion:.4f}, iterations = {iters}")

        if distortion < best_distortion:
            best_distortion = distortion
            best_labels = labels

    print(f"\nBest distortion: {best_distortion:.4f}")
    print(f"Cluster sizes: {np.bincount(best_labels)}")

    import geopandas
    # Use 10m high-resolution dataset for complete coverage (167/167 countries)
    world = geopandas.read_file('https://naturalearth.s3.amazonaws.com/10m_cultural/ne_10m_admin_0_countries.zip')

    # Use NAME_LONG field for best country name matching
    world['name'] = world['NAME_LONG'].str.strip()
    names_clean = [name.strip() for name in names]

    world['cluster'] = np.nan

    # Assign cluster labels to countries
    for i, name in enumerate(names_clean):
        world.loc[world['name'] == name, 'cluster'] = best_labels[i]

    # Plot the map
    fig, ax = plt.subplots(figsize=(15, 10))
    world.plot(column='cluster', ax=ax, legend=True, cmap='tab10',
               missing_kwds={"color": "lightgrey", "label": "Other countries"})
    ax.set_title(f'K-Means Clustering (k={k})\nBest distortion: {best_distortion:.2f}', fontsize=16)
    ax.axis('off')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    data = load_data("Country-data.csv")
    features = [calc_features(row) for row in data]
    names = [row["country"] for row in data]
    features_normalized = normalize_features(features)
    
    # Test HAC
    n = 50
    Z = hac(features_normalized[:n], linkage_type="complete")
    np.savetxt("my_output.txt", Z) # Compare with provided output.txt
    
    # Compare with output.txt if it exists
    import os
    if os.path.exists("output.txt"):
        expected_Z = np.loadtxt("output.txt")
        print("Max difference between my Z and expected Z:", np.max(np.abs(Z - expected_Z)))
        
    # Visualize dendrogram (use smaller n for readability)
    n = 20
    Z_small = hac(features_normalized[:n], linkage_type="complete")
    fig = fig_hac(Z_small, names[:n])
    # plt.show() # Disabled to not block terminal
    
    # Test k-means
    np.random.seed(42) # For reproducible results
    labels, centers, distortion, iters = kmeans(features_normalized[:n], k=5)
    print(f"K-means converged in {iters} iterations")
    print(f"Total distortion: {distortion}")
    print(f"Cluster labels: {labels}")
    
    # World Map Visualization
    print("\nGenerating World Map Visualizations...")
    
    # HAC world map visualization
    Z_hac = hac(features_normalized, linkage_type="complete")
    worldmap_hac(Z_hac, names, K_clusters=20)
    
    # K-means world map visualization (runs multiple times internally)
    kmeans_world_map(features_normalized, names, k=20, num_runs=10)