import numpy as np
from scipy.spatial import KDTree
from scipy.spatial.distance import directed_hausdorff

def hausdorff_distance(u, v):
    u_clean = u[~np.isnan(u).any(axis=1)]
    v_clean = v[~np.isnan(v).any(axis=1)]
    if len(u_clean) == 0 or len(v_clean) == 0:
        return 0.0
    d1 = directed_hausdorff(u_clean, v_clean)[0]
    d2 = directed_hausdorff(v_clean, u_clean)[0]
    return max(d1, d2)

def gap_fill(path, max_step=6.0, segment_step=4.0):
    """缺失值填補：若相鄰點距離過大，進行線性插值"""
    if len(path) < 2:
        return path
    final_coords = [path[0]]
    for k in range(1, len(path)):
        u = final_coords[-1]
        v = path[k]
        dist = np.hypot(v[0] - u[0], v[1] - u[1])
        if dist > max_step:
            n_segments = int(np.ceil(dist / segment_step))
            interpolated_pts = np.linspace(u, v, n_segments + 1)[1:]
            final_coords.extend(interpolated_pts)
        else:
            final_coords.append(v)
    return np.array(final_coords)

def compute_refined_medoid_path_with_milestones(paths, lambda_pull=0.1, alpha_smooth=0.15):
    """
    彈性彈簧循序拉扯軌跡細化演算法 (Sequential Elastic Pulling Refinement)
    """
    milestones = {}
    if len(paths) == 0:
        return np.array([]), milestones, paths
        
    durations = [len(p) for p in paths]
    p15 = np.percentile(durations, 15)
    p85 = np.percentile(durations, 85)
    filtered_paths = [p for p in paths if p15 <= len(p) <= p85]
    if not filtered_paths:
        filtered_paths = paths
        
    n = len(filtered_paths)
    if n <= 2:
        dist_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    dist_matrix[i, j] = hausdorff_distance(filtered_paths[i], filtered_paths[j])
        medoid_idx = np.argmin(dist_matrix.sum(axis=1))
        medoid_path = filtered_paths[medoid_idx].copy()
        milestones['20%'] = medoid_path.copy()
        milestones['50%'] = medoid_path.copy()
        milestones['80%'] = medoid_path.copy()
        milestones['100%'] = medoid_path.copy()
        return gap_fill(medoid_path), milestones, filtered_paths

    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                dist_matrix[i, j] = hausdorff_distance(filtered_paths[i], filtered_paths[j])
    medoid_idx = np.argmin(dist_matrix.sum(axis=1))
    medoid_path = filtered_paths[medoid_idx].copy()
    
    other_paths = [p for idx, p in enumerate(filtered_paths) if idx != medoid_idx]
    
    N = len(other_paths)
    idx_20 = max(0, int(round(N * 0.2)) - 1)
    idx_50 = max(0, int(round(N * 0.5)) - 1)
    idx_80 = max(0, int(round(N * 0.8)) - 1)
    
    refined = medoid_path.copy()
    
    for idx, path_j in enumerate(other_paths):
        tree = KDTree(path_j)
        for k in range(1, len(refined) - 1):
            _, q_idx = tree.query(refined[k])
            refined[k] = (1.0 - lambda_pull) * refined[k] + lambda_pull * tree.data[q_idx]
            
        for k in range(1, len(refined) - 1):
            refined[k] = refined[k] + alpha_smooth * (refined[k-1] + refined[k+1] - 2.0 * refined[k])
            
        if idx == idx_20:
            milestones['20%'] = refined.copy()
        elif idx == idx_50:
            milestones['50%'] = refined.copy()
        elif idx == idx_80:
            milestones['80%'] = refined.copy()
            
    milestones['100%'] = refined.copy()
    
    if '20%' not in milestones: milestones['20%'] = refined.copy()
    if '50%' not in milestones: milestones['50%'] = refined.copy()
    if '80%' not in milestones: milestones['80%'] = refined.copy()
    
    final_coords = gap_fill(refined)
    return final_coords, milestones, filtered_paths

def reconstruct_transit_path(z1, z2, t_start, t_end, user_hubs, medoid_routes):
    """
    吃群到群 (z1, z2) 與時間區間 (t_start, t_end) 等數據，重構並回傳中間的經緯度點序列
    """
    T = t_end - t_start + 1
    exact_start = np.array(user_hubs[z1])
    exact_end = np.array(user_hubs[z2])
    
    c1 = (int(round(exact_start[0] / 5.0) * 5), int(round(exact_start[1] / 5.0) * 5))
    c2 = (int(round(exact_end[0] / 5.0) * 5), int(round(exact_end[1] / 5.0) * 5))
    
    route = medoid_routes.get((c1, c2))
    if route is not None and len(route) >= 2:
        full_route = np.vstack([exact_start, route, exact_end])
        route_len = len(full_route)
        orig_steps = np.linspace(0, 1, route_len)
        target_steps = np.linspace(0, 1, T)
        interp_x = np.interp(target_steps, orig_steps, full_route[:, 0])
        interp_y = np.interp(target_steps, orig_steps, full_route[:, 1])
        return np.column_stack((interp_x, interp_y))
    else:
        return np.linspace(exact_start, exact_end, T)
