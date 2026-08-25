# Optimal-Resistance-Value

Resistor Combination Value Predictor  

The purpose of the model is that it uses 12 standard resistor values from 1 to 10 and then multiplies each resistor in the combination by the correct decade (10, 100, 1000, etc.) to get the final resistors value in an optimal and efficient way. The model needs to take a requested resistance value and output the six resistors to combine to get that value in  10% margin of error. 

A program makes a nested for loop that corresponds to each resistor values in order to make different combinations of resistor values. These combinations serve as the training data for the project.

PREQUISITES

Before running the scripts, ensure you have Python 3.8+ installed along with the following libraries: 

pip install numpy tensorflow matplotlib 


Project Structure

main.py: Script that calculates all possible combinations of the resistor set and saves them to training_data.csv 

make_training_data.py: The primary data preprocessing script. It generates encoded inputs (target resistance) and outputs (resistor indices) and saves them as CSVs for the model.

train_model.py: The training script that trains the model on the generated data. It saves its calculations to model_test2.h5.

evaluate_model.py: Loads the trained model and runs random tests cases to calculate accuracy and visualize the error distribution. 

How to Replicate
Follow these steps in order to train and test the model:
Step 1: Generate Training Data
Run make_training_data.py. This script iterates through thousands of resistor combinations, calculates the equivalent resistance and applies a 4% tolerance "noise" to help the model generalize.

Outputs from this run: training_inputs.csv (One-hot encoded target values) and training_outputs.csv (One-hot encoded resistor selections).

Step 2: Train the Model
Run train_model.py. This script defines a model with four layers and six separate "heads" (one for each resistor in the circuit).

Output: model_test2.h5 (The saved Keras model) and a loss graph showing training progress.

Step 3: Run Inference and Evaluate
Run evaluate_model.py to see how well the model performs on unseen random values.

Output: A list of predicted vs. expected resistances in the terminal and a Matplotlib histogram showing the distribution of error percentages.

Step 4: Run main script 
Finally, run the main script to get the most optimal resistor values 


The coding files can be accessed through IDEs such as Visual Studio Code or run through Command Window, once all files are downloaded to the hardware.

The .csv files can be accessed through CSV-compatible software such as Microsoft Excel. 
.csv files are contained in the CSV Data folder.
All files follow strict naming conventions. 
All data used is under appropriate licenses. 
The data is all available in the public domain as provided by the case studies. 
It is made available for mostly research purposes and not commercial use.
