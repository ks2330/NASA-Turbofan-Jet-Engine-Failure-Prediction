# NASA Turbofan Jet Engine Failure Prediction

This project aims to predict the Remaining Useful Life (RUL) of NASA turbofan jet engines using the C-MAPSS dataset.

## Dataset

The project uses the Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset provided by NASA. This dataset consists of multivariate time series data from a fleet of simulated turbofan engines under different operating conditions and fault modes.

The dataset is organized into four sub-datasets (FD001, FD002, FD003, FD004) with varying conditions and fault modes.

For more details on the dataset, see the original `readme.txt` located in the `CMaps/` directory or the reference below.

### Reference

> A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", in the Proceedings of the Ist International Conference on Prognostics and Health Management (PHM08), Denver CO, Oct 2008.

## Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/ks2330/NASA-Turbofan-Jet-Engine-Failure-Prediction.git
    cd RUL-NASA-Turbofan-Jet-Engine
    ```

2.  Create a virtual environment and activate it:
    ```bash
    python -m venv venv
    # On Windows use: venv\Scripts\activate
    # On Linux/macOS use: source venv/bin/activate
    ```

3.  Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```

## Usage


To train a model on the FD001 dataset using command-line arguments:
```bash
python train_lstm.py --dataset FD001 --epochs 10 --batch_size 32
```

Alternatively, you can run the script using the provided configuration file (recommended):
```bash
python train_lstm.py --config config.yaml
```

## Project Structure

```
.
├── assets/               # Assets for Restults
│ └── EDA/                # Exploratory Data Analysis
│ └── Training/           # Training and Testing Results
├── CMaps/                # Dataset files from NASA
├── src/                  # Source code for data processing modeling, etc.
│ └── train_lstm.py       # Main training script
├── .gitignore
├── README.md
└── requirements.txt
└── config.yaml           # Config File for training
```