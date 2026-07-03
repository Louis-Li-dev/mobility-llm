import numpy as np
import pandas as pd
import pickle
from scipy.spatial import KDTree
from tqdm import tqdm
from module.clustering import extract_local_hubs
from module.reconstruction import compute_refined_medoid_path_with_milestones

def trim_and_connect_path(path, c_start, c_end):
    """
    修剪路徑以完美連接 centroid：
    - 去程：尋找路徑上離起點 centroid 最近的點，修剪該點前繞遠路的部分，並由起點 centroid 直接出發。
    - 回程/終點：尋找路徑上離終點 centroid 最近的點，截斷該點後的部分，並直接連到終點 centroid。

    Parameters
    ----------
    path : array-like of shape (N, 2)
        需要修剪的經緯度點序列
    c_start : tuple or array of shape (2,)
        起點 centroid 座標
    c_end : tuple or array of shape (2,)
        終點 centroid 座標

    Returns
    -------
    ndarray of shape (M, 2)
        修剪並完美連接起終點後的經緯度點序列
    """
    path = np.array(path)
    if len(path) == 0:
        return np.array([c_start, c_end])
        
    # 1. 尋找與起點 centroid 最近的點 index
    dists_start = np.linalg.norm(path - c_start, axis=1)
    k = np.argmin(dists_start)
    path_trimmed = path[k:]
    
    # 2. 尋找與終點 centroid 最近的點 index
    dists_end = np.linalg.norm(path_trimmed - c_end, axis=1)
    m = np.argmin(dists_end)
    path_trimmed = path_trimmed[:m+1]
    
    # 3. 連接起終點並消除重複點
    result = [c_start]
    for pt in path_trimmed:
        if np.linalg.norm(pt - result[-1]) > 0.1:
            result.append(pt)
    if np.linalg.norm(c_end - result[-1]) > 0.1:
        result.append(c_end)
        
    return np.array(result)


class MobilityCompressionKit:
    """
    個人化空間軌跡壓縮與路徑重建套組 (Mobility Compression & Reconstruction Kit)。
    提供統一的 API 將原始 trajectory (uid, d, t, x, y) 壓縮為 centroid to centroid 的 stays，
    並可匯出模型參數與路徑還原器，再透過壓縮的 stay records 還原為原始 trajectory 格式。

    Examples
    --------
    >>> import pandas as pd
    >>> from module.integration import MobilityCompressionKit
    >>> # 1. 建立測試資料
    >>> data = pd.DataFrame({
    ...     'uid': [1, 1, 1, 1, 1],
    ...     'd': [0, 0, 0, 0, 0],
    ...     't': [10, 20, 30, 40, 50],
    ...     'x': [10.0, 10.1, 20.0, 20.1, 20.2],
    ...     'y': [10.0, 10.0, 20.0, 20.1, 20.0]
    ... })
    >>> # 2. 初始化套組並擬合模型
    >>> kit = MobilityCompressionKit(cluster_eps=2.0, snapping_radius=5.0)
    >>> kit.fit(data)
    >>> # 3. 壓縮資料
    >>> compressed_df = kit.compress(data)
    >>> print(compressed_df)
    >>> # 4. 重建原本 trajectory 資料
    >>> reconstructed_df = kit.reconstruct(compressed_df)
    >>> print(reconstructed_df)
    >>> # 5. 匯出與載入模型
    >>> kit.export_model('model.pkl')
    >>> loaded_kit = MobilityCompressionKit.load_model('model.pkl')
    """

    def __init__(self, cluster_eps=2.0, cluster_min_samples=3, cluster_merge_dist=4.0, 
                 cluster_max_radius=5.0, snapping_radius=5.0, grid_size=5.0):
        """
        初始化壓縮重建套組

        Parameters
        ----------
        cluster_eps : float, default 2.0
            空間分群鄰近半徑 (米)
        cluster_min_samples : int, default 3
            分群最小樣品數 (密集度)
        cluster_merge_dist : float, default 4.0
            群心層級合併距離 (米)
        cluster_max_radius : float, default 5.0
            最大群集包覆半徑 (米)，超過此距離的群集將被拆分
        snapping_radius : float, default 5.0
            將 GPS 點對齊到 Centroid 的最大對齊半徑 (米)
        grid_size : float, default 5.0
            通勤軌跡起終點網格對齊大小 (米)
        """
        self.cluster_eps = cluster_eps
        self.cluster_min_samples = cluster_min_samples
        self.cluster_merge_dist = cluster_merge_dist
        self.cluster_max_radius = cluster_max_radius
        self.snapping_radius = snapping_radius
        self.grid_size = grid_size
        
        # 模型參數
        self.time_bins_per_day = 48
        self.user_local_hubs = {}  # {uid: {centroid_id: (x, y)}}
        self.medoid_routes = {}    # {(c1_grid, c2_grid): route_coords_ndarray}

    def fit(self, df):
        """
        擬合軌跡模型。提取個人化 local hubs 並產生起終點 medoid_routes 快取。

        Parameters
        ----------
        df : pandas.DataFrame
            原始軌跡資料，必須包含 ['uid', 'd', 't', 'x', 'y'] 欄位
        """
        df = df.copy().sort_values(['uid', 'd', 't'])
        self.time_bins_per_day = max(48, int(df['t'].max() + 1))
        
        # 1. 提取所有使用者的 local hubs (centroids)
        for uid, user_group in tqdm(df.groupby('uid'), desc="Fitting local hubs"):
            raw_hubs = extract_local_hubs(
                user_group,
                eps=self.cluster_eps,
                min_samples=self.cluster_min_samples,
                merge_dist=self.cluster_merge_dist,
                max_radius=self.cluster_max_radius
            )
            # 轉為整數座標以移除任何小數點
            self.user_local_hubs[uid] = {cid: (int(round(coords[0])), int(round(coords[1]))) for cid, coords in raw_hubs.items()}
            
        # 2. 提取實際發生的通勤軌跡，並按起終點進行網格對齊分組
        grouped_transits = {}  # {(c1, c2): [path_ndarray, ...]}
        for uid, user_group in tqdm(df.groupby('uid'), desc="Extracting transitions"):
            hubs = self.user_local_hubs[uid]
            hub_ids = list(hubs.keys())
            hub_coords = np.array([hubs[k] for k in hub_ids])
            
            tree_u = KDTree(hub_coords)
            user_coords = user_group[['x', 'y']].values
            dists, idxs = tree_u.query(user_coords)
            
            user_zids = np.full(len(user_group), -1)
            mask_close = dists <= self.snapping_radius
            user_zids[mask_close] = [hub_ids[i] for i in idxs[mask_close]]
            
            in_zone_indices = np.where(user_zids != -1)[0]
            if len(in_zone_indices) < 2:
                continue
            for i in range(len(in_zone_indices) - 1):
                idx1 = in_zone_indices[i]
                idx2 = in_zone_indices[i+1]
                z1 = user_zids[idx1]
                z2 = user_zids[idx2]
                if z1 != z2:
                    path = user_coords[idx1:idx2+1]
                    if len(path) >= 5:  # 過濾太短的通勤路徑
                        c1 = (int(round(hubs[z1][0] / self.grid_size) * self.grid_size), 
                              int(round(hubs[z1][1] / self.grid_size) * self.grid_size))
                        c2 = (int(round(hubs[z2][0] / self.grid_size) * self.grid_size), 
                              int(round(hubs[z2][1] / self.grid_size) * self.grid_size))
                        pair = (c1, c2)
                        if pair not in grouped_transits:
                            grouped_transits[pair] = []
                        grouped_transits[pair].append(path)
                        
        # 3. 預計算並快取全域起終點對的 medoid routes
        for pair, paths_in_pair in tqdm(grouped_transits.items(), desc="Generating route cache"):
            final_p, _, _ = compute_refined_medoid_path_with_milestones(paths_in_pair)
            if len(final_p) >= 2:
                self.medoid_routes[pair] = trim_and_connect_path(final_p, pair[0], pair[1])
            else:
                self.medoid_routes[pair] = np.array([pair[0], pair[1]])

    def compress(self, df):
        """
        將原始 trajectory 資料壓縮為 centroid to centroid 的 stay episodes 集合。

        Parameters
        ----------
        df : pandas.DataFrame
            原始軌跡資料，必須包含 ['uid', 'd', 't', 'x', 'y'] 欄位

        Returns
        -------
        pandas.DataFrame
            壓縮後的 stays 資料集。包含欄位：
            ['uid', 'd_start', 'd_end', 't_start', 't_end', 'centroid_id', 'center_x', 'center_y']
        """
        df = df.copy().sort_values(['uid', 'd', 't'])
        compressed_rows = []
        
        for uid, user_group in df.groupby('uid'):
            hubs = self.user_local_hubs.get(uid)
            if hubs is None:
                # 容錯處理：如果該使用者尚未在 fit 中擬合 local hubs，則動態為其提取
                raw_hubs = extract_local_hubs(
                    user_group,
                    eps=self.cluster_eps,
                    min_samples=self.cluster_min_samples,
                    merge_dist=self.cluster_merge_dist,
                    max_radius=self.cluster_max_radius
                )
                # 轉為整數座標以移除任何小數點
                hubs = {cid: (int(round(coords[0])), int(round(coords[1]))) for cid, coords in raw_hubs.items()}
                self.user_local_hubs[uid] = hubs
                
            hub_ids = list(hubs.keys())
            hub_coords = np.array([hubs[k] for k in hub_ids])
            
            tree_u = KDTree(hub_coords)
            user_coords = user_group[['x', 'y']].values
            dists, idxs = tree_u.query(user_coords)
            
            user_zids = np.full(len(user_group), -1)
            mask_close = dists <= self.snapping_radius
            user_zids[mask_close] = [hub_ids[i] for i in idxs[mask_close]]
            
            # 分組連續停留事件
            changes = np.diff(user_zids) != 0
            change_indices = np.where(changes)[0] + 1
            split_indices = np.concatenate(([0], change_indices, [len(user_zids)]))
            
            for start_idx, end_idx in zip(split_indices[:-1], split_indices[1:]):
                zid = user_zids[start_idx]
                if zid != -1:
                    group = user_group.iloc[start_idx:end_idx]
                    compressed_rows.append({
                        'uid': uid,
                        'd_start': group['d'].iloc[0],
                        'd_end': group['d'].iloc[-1],
                        't_start': group['t'].iloc[0],
                        't_end': group['t'].iloc[-1],
                        'centroid_id': zid,
                        'center_x': int(round(hubs[zid][0])),
                        'center_y': int(round(hubs[zid][1]))
                    })
                    
        if len(compressed_rows) > 0:
            return pd.DataFrame(compressed_rows)
        else:
            return pd.DataFrame(columns=['uid', 'd_start', 'd_end', 't_start', 't_end', 'centroid_id', 'center_x', 'center_y'])

    def get_transit_path(self, uid, z1, z2):
        """
        根據使用者 ID 與起點、終點 centroid_id 回傳重建的路徑 ( trimmed ndarray 序列) 。

        Parameters
        ----------
        uid : any
            使用者 ID
        z1 : int
            起點 centroid_id
        z2 : int
            終點 centroid_id

        Returns
        -------
        ndarray of shape (N, 2)
            重建路徑的經緯度點序列
        """
        hubs = self.user_local_hubs.get(uid)
        if hubs is None or z1 not in hubs or z2 not in hubs:
            # 容錯：若無資料則回傳 None 或空數組
            return np.array([])
            
        exact_start = np.array(hubs[z1])
        exact_end = np.array(hubs[z2])
        
        c1 = (int(round(exact_start[0] / self.grid_size) * self.grid_size), 
              int(round(exact_start[1] / self.grid_size) * self.grid_size))
        c2 = (int(round(exact_end[0] / self.grid_size) * self.grid_size), 
              int(round(exact_end[1] / self.grid_size) * self.grid_size))
              
        route = self.medoid_routes.get((c1, c2))
        if route is not None and len(route) >= 2:
            path = trim_and_connect_path(route, exact_start, exact_end)
            return np.round(path).astype(int)
        else:
            return np.round(np.array([exact_start, exact_end])).astype(int)

    def reconstruct(self, compressed_df):
        """
        給定特定壓縮資料格式，重建該使用者整條資料。
        還原原本 (uid, d, t, x, y) 格式，中間用重建路徑連結。

        Parameters
        ----------
        compressed_df : pandas.DataFrame
            壓縮後的 stays 資料集，必須包含：
            ['uid', 'd_start', 'd_end', 't_start', 't_end', 'centroid_id', 'center_x', 'center_y']

        Returns
        -------
        pandas.DataFrame
            重建後的完整軌跡 DataFrame。欄位包含：['uid', 'd', 't', 'x', 'y']
        """
        reconstructed_dfs = []
        
        for uid, user_group in tqdm(compressed_df.groupby('uid'), desc="Reconstructing trajectories"):
            hubs = self.user_local_hubs.get(uid)
            if hubs is None:
                # 容錯：從壓縮資料中重新構建 local hubs 對照表
                hubs = {}
                for _, row in user_group.iterrows():
                    hubs[row['centroid_id']] = (int(round(row['center_x'])), int(round(row['center_y'])))
                    
            # 排序 compressed 資料
            user_group = user_group.copy().sort_values(['d_start', 't_start'])
            
            user_coords = []
            user_timestamps = []
            
            for idx, row in enumerate(user_group.itertuples()):
                # 1. 計算當前 stay episode 區間
                ts_start = int(row.d_start) * self.time_bins_per_day + int(row.t_start)
                ts_end = int(row.d_end) * self.time_bins_per_day + int(row.t_end)
                
                # 2. 如果存在前一個 stay episode，計算並填充中間 transition gap 路徑
                if idx > 0:
                    prev_row = user_group.iloc[idx - 1]
                    prev_ts_end = int(prev_row.d_end) * self.time_bins_per_day + int(prev_row.t_end)
                    
                    if ts_start > prev_ts_end + 1:
                        z1 = prev_row.centroid_id
                        z2 = row.centroid_id
                        T = ts_start - prev_ts_end - 1
                        
                        exact_start = np.array(hubs[z1])
                        exact_end = np.array(hubs[z2])
                        
                        c1 = (int(round(exact_start[0] / self.grid_size) * self.grid_size), 
                              int(round(exact_start[1] / self.grid_size) * self.grid_size))
                        c2 = (int(round(exact_end[0] / self.grid_size) * self.grid_size), 
                              int(round(exact_end[1] / self.grid_size) * self.grid_size))
                              
                        route = self.medoid_routes.get((c1, c2))
                        if route is not None and len(route) >= 2:
                            # 修剪並連接到 precise start / end centroids 座標
                            full_route = trim_and_connect_path(route, exact_start, exact_end)
                            route_len = len(full_route)
                            orig_steps = np.linspace(0, 1, route_len)
                            # 生成含兩端起終點的目標插值點，並修剪掉起終點以填補 gap
                            target_steps = np.linspace(0, 1, T + 2)
                            interp_x = np.interp(target_steps, orig_steps, full_route[:, 0])
                            interp_y = np.interp(target_steps, orig_steps, full_route[:, 1])
                            transit_coords = np.column_stack((interp_x, interp_y))[1:-1]
                        else:
                            # 缺省無快取路徑，使用線性插值填充
                            transit_coords = np.linspace(exact_start, exact_end, T + 2)[1:-1]
                            
                        # 添加 transition 區間的 points
                        for step_idx, ts in enumerate(range(prev_ts_end + 1, ts_start)):
                            user_timestamps.append(ts)
                            user_coords.append(transit_coords[step_idx])
                            
                # 3. 添加當前 stay 區間的 points (座標為 center 座標)
                center_coords = np.array([row.center_x, row.center_y])
                for ts in range(ts_start, ts_end + 1):
                    user_timestamps.append(ts)
                    user_coords.append(center_coords)
                    
            if len(user_timestamps) > 0:
                user_coords = np.array(user_coords)
                user_df = pd.DataFrame({
                    'uid': uid,
                    'd': [int(ts // self.time_bins_per_day) for ts in user_timestamps],
                    't': [int(ts % self.time_bins_per_day) for ts in user_timestamps],
                    'x': np.round(user_coords[:, 0]).astype(int),
                    'y': np.round(user_coords[:, 1]).astype(int)
                })
                reconstructed_dfs.append(user_df)
                
        if len(reconstructed_dfs) > 0:
            return pd.concat(reconstructed_dfs, ignore_index=True)
        else:
            return pd.DataFrame(columns=['uid', 'd', 't', 'x', 'y'])

    def export_model(self, filepath):
        """
        匯出套組模型 (包含 hyperparameters, user_local_hubs, medoid_routes) 到指定檔案路徑 (Pickle) 。

        Parameters
        ----------
        filepath : str
            儲存模型之二進位檔案路徑
        """
        model_data = {
            'hyperparameters': {
                'cluster_eps': self.cluster_eps,
                'cluster_min_samples': self.cluster_min_samples,
                'cluster_merge_dist': self.cluster_merge_dist,
                'cluster_max_radius': self.cluster_max_radius,
                'snapping_radius': self.snapping_radius,
                'grid_size': self.grid_size,
                'time_bins_per_day': self.time_bins_per_day
            },
            'user_local_hubs': self.user_local_hubs,
            'medoid_routes': self.medoid_routes
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

    @classmethod
    def load_model(cls, filepath):
        """
        從指定檔案載入模型資料，並還原初始化 MobilityCompressionKit 物件。

        Parameters
        ----------
        filepath : str
            儲存模型之二進位檔案路徑

        Returns
        -------
        MobilityCompressionKit
            載入完成的擬合套組實例
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
            
        hparams = model_data['hyperparameters']
        kit = cls(
            cluster_eps=hparams.get('cluster_eps', 2.0),
            cluster_min_samples=hparams.get('cluster_min_samples', 3),
            cluster_merge_dist=hparams.get('cluster_merge_dist', 4.0),
            cluster_max_radius=hparams.get('cluster_max_radius', 5.0),
            snapping_radius=hparams.get('snapping_radius', 5.0),
            grid_size=hparams.get('grid_size', 5.0)
        )
        kit.time_bins_per_day = hparams.get('time_bins_per_day', 48)
        kit.user_local_hubs = model_data['user_local_hubs']
        kit.medoid_routes = model_data['medoid_routes']
        return kit
