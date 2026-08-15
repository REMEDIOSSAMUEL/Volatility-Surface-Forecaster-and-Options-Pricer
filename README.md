# Volatility-Surface-Forecaster-and-Options-Pricer

This repository contains a quantitative finance pipeline that uses machine learning to dynamically price stock options. It pulls live market data, trains a neural network to model a continuous Implied Volatility (IV) surface, and feeds those predictions into the Black-Scholes equation.

By default, the script looks at the `SPCX` ticker via Yahoo Finance, but this can easily be swapped out for any standard equity or index ticker.

## How It Works

1. **Data Collection**: Scrapes live Out-of-the-Money (OTM) calls and puts using `yfinance`.
2. **Feature Engineering**: Calculates Time to Maturity (TTM) and log moneyness. It cleans the dataset by filtering out illiquid contracts and wild bid-ask spread anomalies.
3. **Model Training**: Uses a 3-layer PyTorch neural network to predict IV. 
4. **Arbitrage Prevention**: The training loop includes a custom convexity penalty. It calculates the second derivative of IV with respect to moneyness using PyTorch's `autograd`. If the surface becomes concave (which theoretically allows for butterfly arbitrage), the model is heavily penalised.
5. **Visualization**: Plots the raw market data alongside the AI-predicted 3D volatility surface using `matplotlib`.
6. **Pricing**: Plugs a random option contract into the classic Black-Scholes formula, using the current 13-week Treasury yield (`^IRX`) as the risk-free rate and the neural network's IV prediction to calculate a theoretical fair price.

## Prerequisites

You'll need Python 3.8+ and the following libraries installed:

```bash
pip install yfinance pandas numpy matplotlib scipy torch scikit-learn
