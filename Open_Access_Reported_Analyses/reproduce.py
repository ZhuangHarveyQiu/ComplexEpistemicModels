"""Regenerate only reported summaries/figures; use --bootstrap to rerun 10k resamples.
MCMC refits are optional separate scripts, never launched by this runner.
"""
from pathlib import Path
import subprocess,sys,argparse
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--bootstrap',action='store_true');a=p.parse_args()
def run(file):subprocess.run([sys.executable,str(R/file)],cwd=R,check=True)
run('Experiments_1_2/scripts/00_prepare.py')
run('Experiments_1_2/scripts/05_descriptives.py')
if a.bootstrap:run('Experiments_1_2/scripts/02_bootstrap.py')
run('Experiments_1_2/scripts/04_pair_summaries.py')
run('Experiments_1_2/scripts/03_outputs.py')
run('Experiment_3/main_text/scripts/00_prepare.py')
run('Experiment_3/main_text/scripts/02_describe_bootstrap.py')
run('Experiment_3/main_text/scripts/01_models.py')
run('Experiment_3/main_text/scripts/03_figures.py')
run('Experiment_3/supplementary/scripts/01_sensitivity_models.py')
run('Experiment_3/supplementary/scripts/03_summarize.py')
run('Experiment_3/supplementary/scripts/05_figures.py')
run('clean_outputs.py')
print('Reproduction complete. No unreported model families were run.')
