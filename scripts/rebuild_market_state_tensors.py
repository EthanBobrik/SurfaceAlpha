"""
Rebuilds only the market_state processed tensors from the canonical table.

Use this after re-fetching market_state with a corrected scale (e.g. fixing
risk_free_rate from daily fraction to annualized fraction) without having to
redo the full build_surface pipeline.

Usage:
    ACTIVE_SYMBOLS=liquid_core DATA_DIR=./data/liquid_core \
        python scripts/rebuild_market_state_tensors.py
"""
import sys
import os
import logging
from pathlib import Path

import pandas as pd
import torch

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, str(Path(project_root) / 'src'))

from volregime.data.feature_eng import build_market_state_vector
from volregime.utils.config import load_config
from volregime.utils.io import save_tensor

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

cfg = load_config()
canonical_dir = Path(cfg['paths']['canonical_dir'])
processed_dir = Path(cfg['paths']['processed_dir'])
market_state_cfg = cfg['data']['market_state']

sample_index = pd.read_parquet(processed_dir / 'sample_index.parquet')
market_state = pd.read_parquet(canonical_dir / 'market_state_canonical.parquet')
market_state['date'] = market_state['date'].astype(str)

log.info("Rebuilding market_state tensors for %d samples...", len(sample_index))

rebuilt, missing = 0, 0
for _, row in sample_index.iterrows():
    date_str = str(row['date'])
    ms_rows = market_state[market_state['date'] == date_str]
    if len(ms_rows) == 0:
        missing += 1
        continue
    mkt_vec = build_market_state_vector(ms_rows.iloc[0], market_state_cfg)
    save_tensor(torch.tensor(mkt_vec), processed_dir / row['mkt_path'])
    rebuilt += 1

log.info("Done. Rebuilt=%d  Missing=%d", rebuilt, missing)
