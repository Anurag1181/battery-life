"""Run analysis stages in dependency order. Invoke from project root."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
STAGES = ['features','eda','classical','deep','evaluate','explain','figures','report']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['all',*STAGES],default='all',nargs='?')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/default.yaml')
    args = parser.parse_args()
    os.chdir(ROOT)
    cfg = yaml.safe_load(args.config.read_text())
    for stage in STAGES if args.stage=='all' else [args.stage]:
        if stage=='classical':
            from src.train_classical import train
            train(cfg['classical_trials'])
        elif stage=='deep':
            from src.train_deep import train
            train(cfg['deep_max_epochs'], cfg.get('deep_cpu_workers', 1))
        else:
            call = {'features':['-m','src.feature_engineering'],'eda':['-m','src.visualization','--eda'],
                    'evaluate':['-m','src.evaluation'],'explain':['-m','src.explainability'],
                    'figures':['-m','src.visualization'],'report':['scripts/generate_report.py']}[stage]
            subprocess.run([sys.executable,*call],check=True)


if __name__=='__main__':
    main()
