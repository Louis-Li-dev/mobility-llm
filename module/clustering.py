import pandas as pd
import numpy as np
from scipy.spatial import KDTree
from sklearn.cluster import AgglomerativeClustering, KMeans

def custom_dbscan(coords, eps=2.0, min_samples=3):
    """
    Custom density-based clustering:
    - Finds neighbors within distance 'eps' for each point.
    - Points with >= min_samples neighbors are core points.
    - Core points and their reachable neighbors are grouped into clusters.
    """
    n_points = len(coords)
    if n_points == 0:
        return np.array([])
        
    tree = KDTree(coords)
    neighbors = tree.query_ball_point(coords, r=eps)
    
    is_core = np.array([len(nb) >= min_samples for nb in neighbors])
    labels = np.full(n_points, -1, dtype=int)
    cluster_id = 0
    
    for i in range(n_points):
        if labels[i] != -1 or not is_core[i]:
            continue
            
        queue = [i]
        labels[i] = cluster_id
        
        head = 0
        while head < len(queue):
            curr = queue[head]
            head += 1
            
            for neighbor_idx in neighbors[curr]:
                if labels[neighbor_idx] == -1:
                    labels[neighbor_idx] = cluster_id
                    if is_core[neighbor_idx]:
                        queue.append(neighbor_idx)
                        
        cluster_id += 1
        
    return labels

def split_cluster_recursive(cluster_points, max_radius=5.0):
    """
    Recursively splits a cluster of points using 2-means clustering
    until all points in the sub-clusters are within max_radius of their centroid.
    """
    centroid = cluster_points.mean(axis=0)
    dists = np.linalg.norm(cluster_points - centroid, axis=1)
    
    if dists.max() <= max_radius:
        return [cluster_points]
        
    km = KMeans(n_clusters=2, random_state=42, n_init='auto').fit(cluster_points)
    pts_0 = cluster_points[km.labels_ == 0]
    pts_1 = cluster_points[km.labels_ == 1]
    
    sub_clusters = []
    if len(pts_0) > 0:
        sub_clusters.extend(split_cluster_recursive(pts_0, max_radius))
    if len(pts_1) > 0:
        sub_clusters.extend(split_cluster_recursive(pts_1, max_radius))
        
    return sub_clusters

def extract_local_hubs(user_group, eps=2.0, min_samples=3, merge_dist=4.0, max_radius=5.0):
    """
    Personalized local hubs extraction:
    - Runs custom_dbscan on ALL coordinates of a user.
    - Automatically captures stay points and revisited centroids.
    - Applies a collapsing/shrinkage mechanism: splits clusters exceeding max_radius.
    - Agglomeratively merges nearby centroids (distance < merge_dist).
    """
    user_group = user_group.copy().sort_values(['d', 't'])
    coords = user_group[['x', 'y']].values
    
    # Run custom DBSCAN on all points
    labels = custom_dbscan(coords, eps=eps, min_samples=min_samples)
    
    unique_zones = set(labels) - {-1}
    if len(unique_zones) == 0:
        return {0: (coords[:, 0].mean(), coords[:, 1].mean())}
        
    # Group coordinates by cluster label and split those that are too wide
    final_sub_clusters = []
    for label in unique_zones:
        cluster_pts = coords[labels == label]
        if len(cluster_pts) > 0:
            sub_splits = split_cluster_recursive(cluster_pts, max_radius=max_radius)
            final_sub_clusters.extend(sub_splits)
            
    if len(final_sub_clusters) == 0:
        return {0: (coords[:, 0].mean(), coords[:, 1].mean())}
        
    # Calculate centroids of the split sub-clusters
    centroids_list = [sc.mean(axis=0) for sc in final_sub_clusters]
    
    # Merge centroids that are extremely close
    if len(centroids_list) >= 2:
        centroids_arr = np.array(centroids_list)
        agg = AgglomerativeClustering(n_clusters=None, distance_threshold=merge_dist, linkage='single')
        merge_labels = agg.fit_predict(centroids_arr)
        
        merged_groups = {}
        for sc, ml in zip(final_sub_clusters, merge_labels):
            if ml not in merged_groups:
                merged_groups[ml] = []
            merged_groups[ml].append(sc)
            
        centroids_dict = {}
        for ml, groups in merged_groups.items():
            all_pts = np.concatenate(groups, axis=0)
            centroids_dict[ml] = (all_pts[:, 0].mean(), all_pts[:, 1].mean())
    else:
        centroids_dict = {i: (c[0], c[1]) for i, c in enumerate(centroids_list)}
        
    return centroids_dict

