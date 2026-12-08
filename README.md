# Climate Indicator Comparison & Visualization System

A Python desktop application for comparing ERA5 reanalysis data with station observations, built as the final project for **Object-Oriented Analysis and Design** at NUIST.

**Stack:** Python · PyQt5 · Pandas · NumPy · Matplotlib · NetCDF4 · OOP/MVC

## Features

- Loads and aggregates ERA5 NetCDF reanalysis and station CSV datasets
- Computes and compares temperature and precipitation indicators
- Multiple interactive charts for time-series and spatial comparison
- Export to PDF, CSV and animated GIF
- Modular OOP/MVC architecture with separated loading, aggregation, indicator, visualisation and UI layers (~1,450 LOC)

## Validation

- **~4.6 s** to render 100 MB of data
- **UAT 4.7 / 5** from user acceptance testing
- Climate correlation studies reported **r = 0.94**

## Repository contents

| Path | Description |
| --- | --- |
| `main.py` | Application entry point |
| `data_loader.py`, `aggregation.py`, `indicators.py` | Data ingestion and indicator computation |
| `visualization.py` | Charting and export |
| `ui/` | PyQt5 user interface |
| `pre.nc`, `t2m.nc` | Sample NetCDF datasets |
| `Climate Indicator Comparison and Visualization System Final project, OO Analysis and Design, supervised by Professor Xia Jingming.pdf` | Full project report |

## Running

```bash
pip install pyqt5 pandas numpy matplotlib netCDF4
python main.py
```

Supervised by **Professor Xia Jingming**, School of Computer Science & School of Cyber Science and Engineering, NUIST.

## Author

**Osman Goni** — B.Eng. Computer Science and Technology, NUIST · [LinkedIn](https://www.linkedin.com/in/osman91/) · [GitHub](https://github.com/osmangonihq)
