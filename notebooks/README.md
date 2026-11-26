# notebooks/

Exploration only. Anything that feeds a deliverable goes through `pipelines/`.

- Number notebooks in workflow order: `01_data_cleaning.ipynb`, `02_eda.ipynb`, `03_modelling_<group>.ipynb`, ...
- Start each one from [00_template.ipynb](00_template.ipynb): its first cell finds the repo root, so it runs from anywhere in the project, and it loads the config.
- Put one-off analyses in `analysis/` and superseded notebooks in `archive/`.
- Clear outputs before committing if they show row-level data.
