import os
import sys
import re
import json
import pandas as pd
from module.integration import MobilityCompressionKit

def parse_config(filepath):
    """
    自訂解析 config 檔案 (支援 JSON 與 YAML-like 格式)，不需要外部 yaml 套件相依。
    """
    config = {'data': None, 'params': {}}
    if not os.path.exists(filepath):
        return config
        
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # 嘗試解析為 JSON
        try:
            data = json.loads("".join(lines))
            if 'data' in data:
                config['data'] = data['data']
            if 'params' in data:
                config['params'] = data['params']
            return config
        except Exception:
            pass
            
        # 逐行自訂解析 (YAML-like key-value)
        in_params = False
        for line in lines:
            line_str = line.strip()
            if not line_str or line_str.startswith('#'):
                continue
            if line_str.startswith('data:'):
                config['data'] = line_str.split(':', 1)[1].strip()
            elif line_str.startswith('params:'):
                in_params = True
            elif in_params and ':' in line_str:
                match = re.match(r'^\s*([a-zA-Z0-9_-]+)\s*:\s*(.*)$', line_str)
                if match:
                    k = match.group(1).strip()
                    v = match.group(2).strip()
                    # 轉換型態
                    try:
                        if '.' in v:
                            v = float(v)
                        else:
                            v = int(v)
                    except ValueError:
                        pass
                    config['params'][k] = v
    except Exception as e:
        print(f"Warning: Failed to parse {filepath}: {e}")
    return config

def main():
    data_path = None
    params = {}
    config_file = 'data_paths.txt'
    
    # 1. 讀取預設設定檔案
    config = parse_config(config_file)
    data_path = config.get('data')
    params = config.get('params', {})
    
    # 2. 檢查命令列參數，若有傳入則覆蓋 data_path
    if len(sys.argv) > 1:
        data_path = sys.argv[1]
        print(f"Using command-line data path: {data_path}")
    else:
        if data_path:
            print(f"Using data path from {config_file}: {data_path}")
        else:
            print("Error: No data path provided. Specify via CLI argument or data_paths.txt.")
            sys.exit(1)
            
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at: {data_path}")
        sys.exit(1)
        
    # 3. 載入原始資料
    print(f"Loading raw trajectory data from {data_path}...")
    if data_path.endswith('.parquet'):
        df = pd.read_parquet(data_path)
    else:
        df = pd.read_csv(data_path)
        
    print(f"Loaded dataset with {len(df)} points.")
    
    # 4. 初始化與擬合套組
    print("Initializing MobilityCompressionKit with parameters:")
    print(params)
    kit = MobilityCompressionKit(
        cluster_eps=params.get('cluster_eps', 2.0),
        cluster_min_samples=params.get('cluster_min_samples', 3),
        cluster_merge_dist=params.get('cluster_merge_dist', 4.0),
        cluster_max_radius=params.get('cluster_max_radius', 5.0),
        snapping_radius=params.get('snapping_radius', 5.0),
        grid_size=params.get('grid_size', 5.0)
    )
    
    print("Fitting model and generating route cache...")
    kit.fit(df)
    
    # 5. 執行壓縮
    print("Compressing trajectories...")
    compressed_df = kit.compress(df)
    print(f"Original points: {len(df)}, Compressed stays: {len(compressed_df)}")
    
    # 6. 匯出結果
    output_dir = 'compressed_data'
    os.makedirs(output_dir, exist_ok=True)
    
    model_output = os.path.join(output_dir, 'mobility_kit.pkl')
    data_output = os.path.join(output_dir, 'compressed_stays.parquet')
    
    print(f"Exporting model to {model_output}...")
    kit.export_model(model_output)
    
    print(f"Exporting compressed stays data to {data_output}...")
    compressed_df.to_parquet(data_output)
    
    print("Data build and model training completed successfully!")

if __name__ == '__main__':
    main()
