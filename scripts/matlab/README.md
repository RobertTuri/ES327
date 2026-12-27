# MATLAB / Simulink

Python owns data ingest, cleaning and the assumptions register; MATLAB/Simulink reads the
same processed files, so both sides use one source of truth.

- **Exchange format**: Parquet (`parquetread` in MATLAB R2019a+) or CSV from `data/interim/`.
  Read assumptions from `configs/base.yaml` with a YAML toolbox.
- **Layout**: put functions in `scripts/matlab/+waste_heat_model/` (package folder), models in
  `scripts/matlab/models/`, run scripts in `scripts/matlab/scripts/`. Run `scripts/matlab/startup.m` to add paths.
- **Simulink in git**: save models as `.slx`, enable *Source Control* in the MATLAB project, and use
  *Compare* (Simulink diff) for reviews. Generated folders (`slprj/`, `*.slxc`) are gitignored.
- **Verification**: when a component exists in both languages (e.g. COP), compare outputs on the
  synthetic dataset and record agreement in `docs/decisions/`.
