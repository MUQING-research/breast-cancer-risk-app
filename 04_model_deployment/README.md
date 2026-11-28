# Shiny runtime package

This directory is the complete deployment boundary for the breast-cancer Shiny app. It contains the entry point, runtime modules, precomputed bundle, runtime dependencies, and stylesheet.

Deploy with:

```bash
python 04_model_deployment/deploy.py --check
python 04_model_deployment/deploy.py
```

The deployment helper uploads only the files listed in `RUNTIME_FILES`. Training code, model tests, documentation, and GitHub helpers are outside this directory and are not uploaded.

The application does not collect visitor location or visit history.
