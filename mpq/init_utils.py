import os
import warnings
import argparse

def initialize_environment(file_name):
    # Suppress specific warnings
    warnings.filterwarnings("ignore", 
        message="Named tensors and all their associated APIs are an experimental feature and subject to change.")

    # Get the file name without extension
    file_name = os.path.basename(file_name)
    name = file_name.split(".")[0]

    return name