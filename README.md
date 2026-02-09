# VanillaPINN for SPM (Single Particle Model)

This repository contains a Physics-Informed Neural Network (PINN) implementation for solving the Single Particle Model (SPM) used in battery modeling.

## Project Structure

- `main.py`: Main entry point for training the PINN.
- `run_multiple.py`: Script to automate sequential training for multiple IDs.
- `input`: Default configuration file.
- `input_gpu`: Optimized configuration for GPU training (larger batch sizes).
- `util/`: Utility scripts for neural network definition, argument parsing, etc.
- `integration_spm/`: Integration routines for SPM.

## Prerequisites

- **Python 3.8+**
- **TensorFlow 2.10** (for GPU support on Windows Native) or **TensorFlow 2.13+** (Linux/WSL2)
- NVIDIA CUDA Toolkit 11.2 & cuDNN 8.1 (if using GPU on Windows)

## Installation

1.  Clone the repository.
2.  Install dependencies:
    ```bash
    pip install tensorflow matplotlib numpy scipy
    ```
    *(Note: version specifics depend on your OS/GPU setup)*

## Usage

### Single Run
To run a single training session with GPU optimization:
```bash
python main.py -i input_gpu -opt
```

### Multiple Runs (Automated)
To run training sequentially for multiple IDs (e.g., 1 to 5):
```bash
python run_multiple.py --start_id 1 --end_id 5 -i input_gpu -opt
```

## License
MIT
