"""
This script trains and evaluates LSTM models to predict the Remaining Useful Life (RUL)
of NASA turbofan jet engines based on the C-MAPSS dataset.

This script is a conversion and cleanup of the original LSTM.ipynb notebook.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
import argparse
import logging
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

# --- Constants and Configuration ---
DATA_DIR = "CMaps"

# --- Utility Functions ---

def set_seed(seed=42):
    """Sets random seeds for reproducibility."""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def setup_logger(log_dir):
    """Sets up and returns a logger that logs to both console and file."""
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "train.log")
    
    logger = logging.getLogger("RUL_Prediction")
    logger.setLevel(logging.INFO)
    
    if not logger.handlers:
        c_handler = logging.StreamHandler()
        f_handler = logging.FileHandler(log_file)
        
        c_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%H:%M:%S')
        f_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        c_handler.setFormatter(c_format)
        f_handler.setFormatter(f_format)
        
        logger.addHandler(c_handler)
        logger.addHandler(f_handler)
        
    return logger

class LoggingCallback(tf.keras.callbacks.Callback):
    """Custom Keras callback to log training progress."""
    def __init__(self, logger):
        super().__init__()
        self.logger = logger
        
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        self.logger.info(f"Epoch {epoch+1:02d} - loss: {logs.get('loss'):.4f} - val_loss: {logs.get('val_loss'):.4f}")

def parse_args():
    """Parses CLI arguments and merges with YAML config if provided."""
    parser = argparse.ArgumentParser(description="Train LSTM for NASA Turbofan RUL Prediction")
    parser.add_argument("--dataset", type=str, help="Dataset ID (e.g., FD001, FD002, FD003, FD004)")
    parser.add_argument("--epochs", type=int, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, help="Training batch size")
    parser.add_argument("--model", type=str, choices=["basic_lstm", "stacked_lstm", "deep_lstm"], help="Model architecture")
    parser.add_argument("--config", type=str, help="Path to YAML configuration file")
    parser.add_argument("--log_dir", type=str, help="Directory to save logs")
    
    args = parser.parse_args()
    
    config = {
        "dataset": "FD001",
        "epochs": 10,
        "batch_size": 32,
        "model": "basic_lstm",
        "learning_rate": 0.001,
        "log_dir": "logs/",
        "model_dir": "models/",
        "seed": 42
    }
    
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            yaml_config = yaml.safe_load(f)
            if yaml_config:
                config.update(yaml_config)
                
    for key, value in vars(args).items():
        if value is not None and key != "config":
            config[key] = value
            
    return config

# --- Function Definitions ---


def load_data(dataset_name, trial, data_dir="CMaps", logger=None):
    """
    Loads and preprocesses a single dataset file (e.g., train_FD003.txt).
    Adds column names and calculates 'life_ratio' for training data.
    """
    columns_titles = (
        [
            "unit_number",
            "time_in_cycles",
            "operational_setting_1",
            "operational_setting_2",
            "operational_setting_3",
        ]
        + [f"sensor_measurement_{i}" for i in range(1, 22)]
        + ["extra1", "extra2"]
    )

    filepath = os.path.join(data_dir, f"{trial}_{dataset_name}.txt")
    df = pd.read_csv(filepath, sep=" ", header=None)
    df.columns = columns_titles
    df = df.drop(columns=["extra1", "extra2"])

    if trial == "train":
        df["life_ratio"] = df["time_in_cycles"] / df.groupby("unit_number")[
            "time_in_cycles"
        ].transform("max")

    if logger:
        logger.info(f"Processed {os.path.basename(filepath)}")
    else:
        print(f"Processed {os.path.basename(filepath)}")
    return df


def add_rul_to_test_data(test_df, dataset_name, data_dir="CMaps", logger=None):
    """
    Calculates and adds the 'life_ratio' for the test dataset using the RUL file.
    """
    # Note: The notebook used RUL_FD001 for test_FD003 data. This script uses the
    # corresponding RUL file for the given dataset_id to ensure correctness.
    # To replicate the notebook's original (but likely incorrect) behavior,
    # you would hardcode `dataset_id=1` in the rul_filepath line.
    rul_filepath = os.path.join(data_dir, f"RUL_{dataset_name}.txt")
    df_rul = pd.read_csv(rul_filepath, sep=" ", header=None)
    df_rul.columns = ["EOL", "Unknown"]
    df_rul = df_rul.drop(columns="Unknown")

    eol_dict = dict(zip(df_rul.index + 1, df_rul["EOL"]))

    test_df["life_ratio"] = test_df["time_in_cycles"] / (
        test_df["unit_number"].map(eol_dict)
        + test_df.groupby("unit_number")["time_in_cycles"].transform("max")
    )

    if logger:
        logger.info(f"Processed {os.path.basename(rul_filepath)}")
    else:
        print(f"Processed {os.path.basename(rul_filepath)}")
    return test_df


def get_unit_and_cycle_info(dataframe):
    """Extracts unit numbers and cycle info."""
    unit_numbers = dataframe["unit_number"]
    cycle_info = dataframe[["unit_number", "time_in_cycles"]].copy()
    return unit_numbers, cycle_info


def build_lstm_model_v1(input_shape):
    """Basic LSTM model."""
    model = Sequential([LSTM(64, input_shape=input_shape), Dense(1)], name="Basic_LSTM")
    return model


def build_lstm_model_v2(input_shape):
    """2-layer LSTM with dropout."""
    model = Sequential(
        [
            LSTM(128, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(64),
            Dense(1),
        ],
        name="Stacked_LSTM",
    )
    return model


def build_lstm_model_v3(input_shape):
    """Deeper NN with different activation functions."""
    model = Sequential(
        [
            LSTM(
                128, input_shape=input_shape, return_sequences=True, activation="tanh"
            ),
            LSTM(64, activation="tanh", return_sequences=True),
            LSTM(32, activation="tanh"),
            Dense(96, activation="relu"),
            Dense(128, activation="relu"),
            Dense(1),
        ],
        name="Deep_LSTM",
    )
    return model


def compile_and_train(
    model, X_train, y_train, X_test, y_test, epochs=10, batch_size=32, learning_rate=0.001, callbacks=None
):
    """Compiles and trains a given model."""
    optimizer = Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss="mse")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1 if callbacks is None else 0,
        callbacks=callbacks
    )
    return model, history


def plot_validation_loss(history, title, save_dir="outputs"):
    """Plots training and validation loss."""
    plt.figure(figsize=(8, 4))
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.title("Training and Validation Loss: " + title)
    plt.legend()
    plt.grid(True)
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f"{title}_loss.png"))
    plt.close()


def evaluate_model(model, X_test, y_test, logger=None):
    """Evaluates the model and returns MSE and predictions."""
    y_pred = model.predict(X_test).flatten()
    mse = mean_squared_error(y_test.flatten(), y_pred)
    if logger:
        logger.info(f"MSE for {model.name}: {mse:.4f}")
    else:
        print(f"MSE for {model.name}: {mse:.4f}")
    return mse, y_pred


def main():
    """Main function to run the RUL prediction pipeline."""
    config = parse_args()
    
    # Setup environment
    os.makedirs(config['log_dir'], exist_ok=True)
    os.makedirs(config.get('model_dir', 'models'), exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    
    logger = setup_logger(config['log_dir'])
    set_seed(config.get('seed', 42))
    
    logger.info("Starting RUL prediction pipeline")
    logger.info(f"Configuration: {config}")

    # --- 1. Load and Preprocess Data ---
    logger.info("--- Loading and Preprocessing Data ---")
    dataset_name = config["dataset"]
    train_df = load_data(dataset_name, "train", DATA_DIR, logger)
    test_df = load_data(dataset_name, "test", DATA_DIR, logger)
    test_df = add_rul_to_test_data(test_df, dataset_name, DATA_DIR, logger)

    _, cycle_test = get_unit_and_cycle_info(test_df)

    # --- 2. Feature Engineering & Scaling ---
    logger.info("--- Feature Engineering and Scaling ---")
    drop_columns = [
        "unit_number",
        "operational_setting_3",
        "sensor_measurement_1",
        "sensor_measurement_5",
        "sensor_measurement_6",
        "sensor_measurement_10",
        "sensor_measurement_16",
        "sensor_measurement_18",
        "sensor_measurement_19",
    ]

    train_df_processed = train_df.drop(columns=drop_columns)
    test_df_processed = test_df.drop(columns=drop_columns)

    low_corr = abs(train_df_processed.corr().loc[["life_ratio"]]) < 0.6
    low_corr_list = list(low_corr.columns[low_corr.iloc[0]])

    train_df_final = train_df_processed.drop(columns=low_corr_list)
    test_df_final = test_df_processed.drop(columns=low_corr_list)

    features = [col for col in train_df_final.columns if col != "life_ratio"]
    target = "life_ratio"

    scaler = MinMaxScaler()
    train_df_final[features] = scaler.fit_transform(train_df_final[features])
    test_df_final[features] = scaler.transform(test_df_final[features])

    # --- 3. Prepare Data for LSTM ---
    logger.info("--- Preparing Data for LSTM model ---")
    X_train = train_df_final.drop(columns=[target]).values.astype(np.float32)
    y_train = train_df_final[target].values.astype(np.float32).reshape(-1, 1)
    X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))

    X_test = test_df_final.drop(columns=[target]).values.astype(np.float32)
    y_test = test_df_final[target].values.astype(np.float32).reshape(-1, 1)
    X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

    logger.info(f"Train X shape: {X_train.shape}, Train y shape: {y_train.shape}")
    logger.info(f"Test X shape: {X_test.shape}, Test y shape: {y_test.shape}")

    # --- 4. Build, Compile, and Train Model ---
    logger.info(f"--- Building and Training {config['model']} Model ---")
    input_shape = (X_train.shape[1], X_train.shape[2])

    model_factories = {
        "basic_lstm": build_lstm_model_v1,
        "stacked_lstm": build_lstm_model_v2,
        "deep_lstm": build_lstm_model_v3,
    }
    
    selected_model_func = model_factories.get(config["model"], build_lstm_model_v1)
    model = selected_model_func(input_shape)
    
    logger.info(f"Training {model.name}...")
    callbacks = [LoggingCallback(logger)]
    model, history = compile_and_train(
        model, X_train, y_train, X_test, y_test, 
        epochs=config["epochs"], 
        batch_size=config["batch_size"],
        learning_rate=config.get("learning_rate", 0.001),
        callbacks=callbacks
    )
    
    plot_validation_loss(history, config['model'])

    # --- 5. Evaluate and Save ---
    logger.info("--- Evaluating Model on Test Data ---")
    mse, y_pred = evaluate_model(model, X_test, y_test, logger)
    
    model_path = os.path.join(config.get('model_dir', 'models'), f"{config['model']}_{dataset_name}.h5")
    model.save(model_path)
    logger.info(f"Model saved to {model_path}")
    
    predictions_df = pd.DataFrame({'Actual_RUL_Ratio': y_test.flatten(), 'Predicted_RUL_Ratio': y_pred})
    preds_path = os.path.join('outputs', f"predictions_{config['model']}_{dataset_name}.csv")
    predictions_df.to_csv(preds_path, index=False)
    logger.info(f"Predictions saved to {preds_path}")

    # --- 6. Visualize Predictions ---
    logger.info("--- Visualizing Predictions on a Sample Unit ---")
    test_unit_to_plot = cycle_test["unit_number"].iloc[0] # dynamically select a valid unit
    unit_cycle_info = cycle_test[cycle_test["unit_number"] == test_unit_to_plot]
    start_index = unit_cycle_info.index.min()
    end_index = unit_cycle_info.index.max() + 1

    plt.figure(figsize=(12, 6))
    plt.scatter(
        unit_cycle_info["time_in_cycles"],
        y_test[start_index:end_index],
        color="b",
        label="Actual Life Ratio",
        alpha=0.6,
    )

    plt.scatter(
        unit_cycle_info["time_in_cycles"],
        y_pred[start_index:end_index],
        color="r",
        label=f"Predicted - {config['model']}",
        marker="x",
        s=50,
    )

    plt.xlabel("Time in Cycles")
    plt.ylabel("Life Ratio")
    plt.title(f"Predicted vs. Actual Life Ratio for Unit {test_unit_to_plot}")
    plt.legend()
    plt.grid(True)
    
    plot_path = os.path.join("outputs", f"predictions_{config['model']}_{dataset_name}.png")
    plt.savefig(plot_path)
    plt.close()
    logger.info(f"Saved prediction plot to {plot_path}")
    
    logger.info("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
