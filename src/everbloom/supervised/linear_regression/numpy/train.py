import yaml
from linear_regression import LinearRegression
# load hyperparameters from a YAML file
config_path = 'config.yml'

# Load hyperparameters from the YAML file
with open(config_path, 'r') as file:
    config = yaml.safe_load(file)

print("Loaded configuration:", config)

# Extract hyperparameters
lr = config['learning_rate']
epochs = config['epochs']


# Initialize and train our model using these parameters
model_yaml = LinearRegression(learning_rate=lr, epochs=epochs)
model_yaml.fit(X_train_scaled, y_train)

print(f"\nSuccessfully trained model using hyperparameters from YAML:")
print(f"Learning Rate: {model_yaml.learning_rate}")
print(f"Epochs: {model_yaml.epochs}")