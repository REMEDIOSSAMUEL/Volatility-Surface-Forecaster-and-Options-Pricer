import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
#from sklearn.model_selection import train_test_split

# This defines the SpaceX stock for use within the ML
asset = yf.Ticker("SPCX")

# Retrieves expiration dates
dates = asset.options

print("\nStarting data collection")

# Finds the most recent price (iloc[-1]) from the "Close" column 
current_price = asset.history(period="1d")["Close"].iloc[-1]

# Empty list for future data
option_chains_list = []

for exp_date in dates:    
    # All options are extracted from yfinance for this date
    option_chain = asset.option_chain(exp_date)
    
    #Chooses call and put options 
    calls = option_chain.calls
    puts = option_chain.puts
    
    #filters for ONLY OTM options
    otm_calls = calls[calls['strike'] > current_price].copy()
    otm_puts = puts[puts['strike'] < current_price].copy()
    
    # Combines them into one dataframe
    combined_otm_options = pd.concat([otm_calls, otm_puts], ignore_index=True)
    
    # Adds a new column as yfinance doesnt include it
    combined_otm_options["expiration date"] = exp_date
    
    # Only keep options that have traded recently
    combined_otm_options = combined_otm_options[combined_otm_options['volume'] > 0]
    
    option_chains_list.append(combined_otm_options)

# Combine options datasets and reindexes the rows    
compiled_options_data = pd.concat(option_chains_list, ignore_index=True)

print(f"\nWe sucessfully collected {len(compiled_options_data)} individual SpaceX option contracts")

# Changes expiration dates from strings to pandas datetime objects (used for calendar maths)
compiled_options_data["expiration date"] = pd.to_datetime(compiled_options_data["expiration date"])

#Retrieves todays exact date and time
today = pd.Timestamp.today()

# Calculates time to option maturity in years
compiled_options_data["time_to_maturity_years"] = (compiled_options_data["expiration date"] - today).dt.days / 365

# Actual Moneyness calcs (creates a new moneyness column) (centers at 0)
compiled_options_data["moneyness"] = np.log(compiled_options_data["strike"] / current_price)

# Removes stale options where IV is close to 0 
compiled_options_data = compiled_options_data[(compiled_options_data['lastPrice'] >= 0.05) & (compiled_options_data['impliedVolatility'] > 0.01)]

# Removes extremes so nn only learns from heavily traded areas
compiled_options_data = compiled_options_data[(compiled_options_data['moneyness'] >= -1.0) & (compiled_options_data['moneyness'] <= 1.0)]

# caps extreme volatilities caused by wide bad ask spreads 
compiled_options_data = compiled_options_data[(compiled_options_data['impliedVolatility'] <= 4.0)]

fig = plt.figure(figsize=(10, 7))

#creates the blank 3D graph
ax = fig.add_subplot(111, projection="3d")

x = compiled_options_data["moneyness"]
y = compiled_options_data["time_to_maturity_years"]
z = compiled_options_data["impliedVolatility"]

#Plots all the option contracts in the dataset, colour-coded based on volatility
scatter = ax.scatter(x, y, z, c=z, cmap='viridis', marker='o', alpha=0.7)

ax.set_xlabel("Moneyness (Strike/Spot)")
ax.set_ylabel("Time to Maturity (Years)")
ax.set_zlabel("Implied Volatility")
ax.set_title("Raw Volatility Surface Scatter")

fig.colorbar(scatter, label="Implied Volatility", pad=0.15)
plt.show()

# .values removes the pandas formatting leaving just a maths matrix
input_features_raw = compiled_options_data[['moneyness', 'time_to_maturity_years']].values

#
target_implied_volatility_raw = compiled_options_data['impliedVolatility'].values.reshape(-1, 1)

#StandardScaler() calculates mean and stdev of the arrays and
# Fit_transform turns the data into a distribution with mean=0 and stdev=1
#We have to scale the data in this way so the neural network looks at the relationships not the raw magnitude
moneyness_ttm_scaler = StandardScaler()
implied_volatility_scaler = StandardScaler()
scaled_input_features = moneyness_ttm_scaler.fit_transform(input_features_raw)
scaled_target_volatility = implied_volatility_scaler.fit_transform(target_implied_volatility_raw)

#Takes the numpy arrays and turns them into PyTorch tensors (used for automatic differentiation)
input_features_tensor = torch.as_tensor(scaled_input_features, dtype=torch.float32)
target_volatility_tensor = torch.as_tensor(scaled_target_volatility, dtype=torch.float32)

#Tensordataset() combines Moneyness TTM and volatility
#DataLoader iterates and dispenses the data in batches
volatility_training_dataset = TensorDataset(input_features_tensor, target_volatility_tensor)
contracts_per_batch = 64
volatility_batch_loader = DataLoader(volatility_training_dataset, batch_size=contracts_per_batch, shuffle=True)

#defines a subclass of nn.Module and takes 2 input variables and maps them to 64 neurons
class VolatilitySurfaceNeuralNet(nn.Module):
    def __init__(self):
        
        """
        def init self is merely an initialisation function - we declare variables so we can loop the data through them without losing the data
        nn.SiLU() creates a continuously differentiable bend which is required
        nn.Linear(x, y) is moving from x neurons to y neurons
        nn.Dropout() drops 10% of neurons randomly per iteration to try to prevent overfitting
        
        """
        
        super(VolatilitySurfaceNeuralNet, self).__init__()
        self.input_to_hidden_layer_1 = nn.Linear(2, 64)
        self.activation_function_1 = nn.SiLU()
        self.dropout_1 = nn.Dropout(p=0.1)
        self.hidden_layer_1_to_2 = nn.Linear(64, 64)
        self.activation_function_2 = nn.SiLU()
        self.dropout_2 = nn.Dropout(p=0.1)
        self.hidden_layer_2_to_3 = nn.Linear(64, 32)
        self.activation_function_3 = nn.SiLU()
        self.final_output_layer = nn.Linear(32, 1)
        
    def forward(self, contract_features):
        
        """
        It passes the data through a layer, applies the SiLU bend, passes it to the next layer, and repeats until it reaches the final output layer, which collapses the 32 neurons down to 1 single numerical prediction
        Financially, its estimating what the implied volatility SHOULD be for a given contract
        """
        
        x = self.activation_function_1(self.input_to_hidden_layer_1(contract_features))
        x = self.dropout_1(x)
        x = self.activation_function_2(self.hidden_layer_1_to_2(x))
        x = self.dropout_2(x)
        x = self.activation_function_3(self.hidden_layer_2_to_3(x))
        
        predicted_implied_volatility = self.final_output_layer(x)
        
        return predicted_implied_volatility

spacex_volatility_model = VolatilitySurfaceNeuralNet()

print("\nModel Architecture Initialised:")
print(spacex_volatility_model)

print("\nStarting Volatility Surface Model Training")

#Mean squared error loss
pricing_error_metric = nn.MSELoss()

#adam optimiser is an algorithm that updates the networks weights based on the training data
model_weight_optimizer = optim.Adam(spacex_volatility_model.parameters(), lr=0.001)

total_training_cycles = 500

loss_history = []

for cycle in range(total_training_cycles):
    spacex_volatility_model.train()
    cumulative_batch_error = 0.0

    for moneyness_and_time_batch, true_implied_vol_batch in volatility_batch_loader:
        
        #Enables gradient tracking so that derivatives can be calculated
        moneyness_and_time_batch.requires_grad_(True)
        model_weight_optimizer.zero_grad()
        
        # Pushes the input data through the nn layers
        predicted_implied_vol = spacex_volatility_model(moneyness_and_time_batch)
        
        # Determines the mean squared error between the models guess and the actual data
        #MSE used to penalise really bad predictions
        mse_loss = pricing_error_metric(predicted_implied_vol, true_implied_vol_batch)
        
        # Calculates 1st derivative of IV wr to Moneyness
        first_derivative = torch.autograd.grad(
            outputs=predicted_implied_vol,
            inputs=moneyness_and_time_batch,
            grad_outputs=torch.ones_like(predicted_implied_vol),
            create_graph=True,
            retain_graph=True
        )[0]
        
        # We only care about the derivative with respect to Moneyness
        #.unsqueeze is to turn the list into a column so autograd doesn't crash (uses matrices)
        first_deriv_moneyness = first_derivative[:, 0].unsqueeze(1)
        
        # Calculates 2nd derivative of IV wr to Moneyness (must always be +ve)
        second_derivative = torch.autograd.grad(
            outputs=first_deriv_moneyness,
            inputs=moneyness_and_time_batch,
            grad_outputs=torch.ones_like(first_deriv_moneyness),
            create_graph=True
        )[0]
        
        second_deriv_moneyness = second_derivative[:, 0]
        
        # Massive penalty for impossible 2nd derivatives - prevents arbitrage
        convexity_loss = torch.mean(torch.clamp(-second_deriv_moneyness, min=0) ** 2)
        
        total_loss = mse_loss + convexity_loss
        
        # Determines the gradient of total loss and updates the internal formula
        total_loss.backward()
        model_weight_optimizer.step()
        
        cumulative_batch_error += total_loss.item()
        
    average_error_per_batch = cumulative_batch_error / len(volatility_batch_loader)
    
    loss_history.append(average_error_per_batch)
        
    # The updated print statement
    if (cycle + 1) % 5 == 0:
        print(f"Cycle [{cycle+1}/{total_training_cycles}] - Total Model Loss: {average_error_per_batch:.4f}")

print("\nTraining Complete! The model should now be able to estimate implied volatility.")    

plt.figure(figsize=(10, 6))
plt.scatter(range(len(loss_history)), loss_history, color='royalblue', s=5, alpha=0.5, label='Training Loss (MSE)')
plt.title("Neural Network Convergence: Prediction Error vs. Cycles", fontsize=14)
plt.xlabel("Training Cycle", fontsize=12)
plt.ylabel("Average Prediction Error (MSE)", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()      

# Puts the nn in evaluation mode (stop learning)
spacex_volatility_model.eval()

lowest_moneyness = compiled_options_data["moneyness"].min()
highest_moneyness = compiled_options_data["moneyness"].max()

shortest_ttm = compiled_options_data["time_to_maturity_years"].min()
longest_ttm = compiled_options_data["time_to_maturity_years"].max()

# Simulated option contracts
simulated_moneyness_levels = np.linspace(lowest_moneyness, highest_moneyness, 50)
simulated_ttm_levels = np.linspace(shortest_ttm, longest_ttm, 50)

#.meshgrid creates two 2D matrices by duplicating the lists against each other
#.ravel takes these matrices and turns it into a single 1D list
Moneyness_Mesh, TTM_Mesh = np.meshgrid(simulated_moneyness_levels, simulated_ttm_levels)
simulated_options_batch = np.column_stack((Moneyness_Mesh.ravel(), TTM_Mesh.ravel()))

# Scales the simulated data as before
normalized_simulated_options = moneyness_ttm_scaler.transform(simulated_options_batch)
simulated_options_tensor = torch.as_tensor(normalized_simulated_options, dtype=torch.float32)

#Actual pricing
with torch.no_grad(): 
    predicted_normalized_iv = spacex_volatility_model(simulated_options_tensor)

#Reverses the scaling during training 
predicted_real_iv = implied_volatility_scaler.inverse_transform(predicted_normalized_iv.numpy())
IV_Surface_Mesh = predicted_real_iv.reshape(Moneyness_Mesh.shape)

fig2 = plt.figure(figsize=(12, 8))
ax2 = fig2.add_subplot(111, projection='3d')

# Creating the 3D surface
surface = ax2.plot_surface(Moneyness_Mesh, TTM_Mesh, IV_Surface_Mesh, cmap='plasma', edgecolor='none', alpha=0.8)

#Plotting the 3D surface
ax2.scatter(compiled_options_data["moneyness"], compiled_options_data["time_to_maturity_years"], compiled_options_data["impliedVolatility"], color='black', s=5, alpha=0.5, label='Raw Market Data')

ax2.set_title('Neural Network Predicted Volatility Surface', fontsize=15)
ax2.set_xlabel('Moneyness (Strike / Spot)', fontsize=12)
ax2.set_ylabel('Time to Maturity (Years)', fontsize=12)
ax2.set_zlabel('Implied Volatility', fontsize=12)
fig2.colorbar(surface, label='Implied Volatility', pad=0.1)
plt.legend()
plt.show()


def black_scholes_call(spot_price, strike_price, time_to_maturity, risk_free_rate, volatility):
    
    """
    Calculates the theoretical price of a European Call option using the Black-Scholes model
    """
    
    #
    d1 = (np.log(spot_price / strike_price) + (risk_free_rate + 0.5 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
    
    #
    d2 = d1 - volatility * np.sqrt(time_to_maturity)
    
    #
    call_price = (spot_price * norm.cdf(d1)) - (strike_price * np.exp(-risk_free_rate * time_to_maturity) * norm.cdf(d2))
    
    return call_price

def black_scholes_put(spot_price, strike_price, time_to_maturity, risk_free_rate, volatility):
    
    """
    Calculates the theoretical price of a European Put option using the Black-Scholes model
    """
    
    #
    d1 = (np.log(spot_price / strike_price) + (risk_free_rate + 0.5 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
    
    #
    d2 = d1 - volatility * np.sqrt(time_to_maturity)
    
    #
    put_price = (strike_price * np.exp(-risk_free_rate * time_to_maturity) * norm.cdf(-d2)) - (spot_price * norm.cdf(-d1))
    
    return put_price

def get_nn_price(spot_price, strike_price, time_to_maturity_years, risk_free_rate):
    """
    Takes live market parameters, queries the trained Neural Network for 
    the Implied Volatility, and dynamically routes to the correct Call/Put BS equation.
    """
    # calculates Log Moneyness same as training
    moneyness = np.log(strike_price / spot_price)
    
    raw_inputs = np.array([[moneyness, time_to_maturity_years]])
    
    # Applies the exact same scaling used during nn training
    scaled_inputs = moneyness_ttm_scaler.transform(raw_inputs)
    input_tensor = torch.as_tensor(scaled_inputs, dtype=torch.float32)
    
    # Queries the model for the scaled IV
    spacex_volatility_model.eval()
    with torch.no_grad(): 
        scaled_predicted_iv = spacex_volatility_model(input_tensor)
        
    # Reverses scaling to get real implied volatility
    real_predicted_iv = implied_volatility_scaler.inverse_transform(scaled_predicted_iv.numpy())[0][0]
    
    # Inputs the NN's IV into the Black-Scholes equation
    if strike_price > spot_price:
    # (OTM Call)
        bs_theoretical_price = black_scholes_call(spot_price=spot_price, strike_price=strike_price, time_to_maturity=time_to_maturity_years, risk_free_rate=risk_free_rate, volatility=real_predicted_iv)
        contract_type = "Call"
    
    else:
        # (OTM Put)
        bs_theoretical_price = black_scholes_put(spot_price=spot_price, strike_price=strike_price, time_to_maturity=time_to_maturity_years, risk_free_rate=risk_free_rate, volatility=real_predicted_iv)
        contract_type = "Put"
        
    return bs_theoretical_price, real_predicted_iv, contract_type

#TTM more than 2 weeks from now
useful_contracts = compiled_options_data[compiled_options_data['time_to_maturity_years'] > 0.04]

#Chooses one completely random contract from the dataset
sample_contract = useful_contracts.sample(n=1).iloc[0]

test_strike = sample_contract['strike']
test_ttm = sample_contract['time_to_maturity_years']
actual_market_iv = sample_contract['impliedVolatility']
actual_market_price = sample_contract['lastPrice']

# Current risk-free rate
rf_ticker = yf.Ticker("^IRX")
latest_rf_yield = rf_ticker.history(period="1d")["Close"].iloc[-1]
current_rf_rate = latest_rf_yield / 100

calculated_price, nn_predicted_iv, contract_type = get_nn_price(spot_price=current_price, strike_price=test_strike, time_to_maturity_years=test_ttm, risk_free_rate=current_rf_rate)

print(f"Contract Details   | Type: OTM {contract_type} | Strike: ${test_strike:.2f} | TTM: {test_ttm:.3f} Years")
print("-" * 61)
print(f"Market Data        | IV: {actual_market_iv:.4f} | Price: ${actual_market_price:.2f}")
print(f"Neural Net Output  | IV: {nn_predicted_iv:.4f} | BS Price: ${calculated_price}")
