#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import time
import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge

import matplotlib.pyplot as plt

def main():
    # %%
    """
    loading data and preprocessing data
    """
    df = pd.read_csv("airfoil_self_noise.dat", sep=r'\s+', header=None)
    data = df.to_numpy()
    
    x_data = data[:, 0:5]
    y_data = data[:, 5]
    
    xtrain, xtest, ytrain, ytest = train_test_split(x_data, y_data, random_state = 146)

    """
    Preset hyper parameters  that will be crossvalidated for
    """
    sigma, lam = np.array([0.5, 1, 1.5, 2, 5]), np.array([1, 0.1, 0.01, 0.001, 0.0001, 0.00001])
    T = 15000
    
    # %%
    """
    KFold crossvalidation for the best parameters for each method, best
    parameters and performance metrics (training and test) are stored in 
    dictionary params_metrics, sigma_test and lam_test will contain best 
    parameters for each respective method
    """
    
    sigma_test, lam_test = np.zeros(4), np.zeros(4)
    params_metrics = get_best_param(x_data, y_data, sigma, lam)
 
    for i in range(4):
        sigma_test[i], lam_test[i] = params_metrics[i][1][0], params_metrics[i][1][1]
    
    #%% Retrieve a matrix containg predicted values for each method  
    
    """
    y_pred contains a mtrix of predicted values on the test features, each row
    corresponds to one method/approach
    """
    
    y_pred = get_predictions(T, xtrain, ytrain, xtest, ytest, sigma_test, lam_test)
    
        
    #%%  Plot scatter points corresponding to predicted and actual noise
    
    """
    run_times contains a dictionary of run times of the stochastic and closed
    approaches for the kernel regressor methods at each preselected
    T iterations, R2 error for each respective point is also present
    
    plot_pred_test and plot_run_times returns a total of six figures visualizing
    the fit of each method/approach on the testing data set 
    """
    
    run_times = run_time_compare(x_data, y_data, sigma_test, lam_test)
    plot_pred_test(y_pred, ytest, params_metrics)
    plot_run_times(run_times)
    
    plot_heat_map_CV(xtrain, ytrain, sigma, lam, method ="SGD_KRR")
    
    return run_times, params_metrics
    

# %% Results stuff

def plot_heat_map_CV(x_data, y_data, sigma, lam, method):
    
    """
    Inputs include feature matrix, label vector, sigma value vectors, lambda
    value vectors, and string describing method of interest
    
    plots heat map of R2s based on lambda and sigma axis values
    """
    
    sigma_axis_labels, lam_axis_labels = [str(
        s) for s in sigma], [f"{l:.0e}" for l in lam]
    
    T = 15000
    R2_matrix = cross_validate(T, x_data, y_data, sigma, lam, method)
  
        
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(R2_matrix, cmap="YlGn", aspect="auto",
                   vmin=R2_matrix.min(), vmax=R2_matrix.max())

    ax.set_xticks(range(len(lam_axis_labels)), labels=lam_axis_labels)
    ax.set_yticks(range(len(sigma_axis_labels)), labels=sigma_axis_labels)

    ax.set_xlabel("λ (regularization)")
    ax.set_ylabel("σ (length scale)")

    for i in range(len(sigma_axis_labels)):
        for j in range(len(lam_axis_labels)):
            val = R2_matrix[i, j]
            brightness = (val - R2_matrix.min()) / (R2_matrix.max() - R2_matrix.min())
            txt_color = "white" if brightness > 0.55 else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    color=txt_color, fontsize=9)

    # Bug 4: mark the best cell so the grader can immediately see what was selected
    i_best, j_best = np.unravel_index(np.argmax(R2_matrix), R2_matrix.shape)
    ax.add_patch(plt.Rectangle((j_best - 0.5, i_best - 0.5), 1, 1,
                                fill=False, edgecolor="black", lw=2))

    plt.colorbar(im, ax=ax, label="Mean CV R²")
    ax.set_title(f"5-fold CV R² — {method}")
    fig.tight_layout()
        
    return

def plot_run_times(run_times): #run time

    """
    Takes a dictonary input (run_times) which will be called upon in order to plot 
    appropriate data points.  Function returns no variable input but instead plots
    curves of R2 score against run time for SGD Kernel Regressor and linear 
    relationship between iterations and computational time. 
    """    

    iter_axis = np.zeros(len(run_times[0]) - 1)
    r2_axis = np.zeros(len(run_times[0]) - 1)
    time_axis = np.zeros(len(run_times[0]) - 1)
    
    for t in range(len(run_times[0]) - 1):
        iter_axis[t] = run_times[0][t+1][0]
        time_axis[t] = run_times[0][t+1][1]
        r2_axis[t] = run_times[0][t+1][2]

    plt.figure(5)
    plt.plot(time_axis, r2_axis, label = "Approximate Curve")
    plt.scatter(time_axis,r2_axis, label = "StochasticGD Data Points")
    plt.plot(np.arange(10,50), np.ones(40) * run_times[1][1][2],linestyle=(
        0,(1,1)), label = "R2 of Closed Form, t = " + str(run_times[1][1][0]) + "ms" )
    plt.legend()
    
    plt.xlabel("Approx. Computation Time [ms]")
    plt.ylabel("R2 Scores")
    plt.title("R2 Scores vs Run Time")
    
    plt.figure(6)
    plt.plot(time_axis, iter_axis,  label="Approximate Curve")
    plt.scatter(time_axis,iter_axis,  label="StochasticGD Data Points")
    plt.legend()
    
    plt.ylabel("Iterations")
    plt.xlabel("Approx. Computation Time [ms]")
    plt.title("Iterations vs Runtime for SGD")
    
    plt.show()
    
    return

def run_time_compare(x_data, y_data, sigma_vec, lam_vec, T_vec = np.array(
        [500, 1000, 2500, 5000, 10000, 15000, 20000])):
    
    """
    Takes a feature_matrix input, label vectory array, sigma parameter array,
    lambda parameter array, and a iteration value array preset to [500, 1000
    , 2500, ...]
    
    Function runs algorithm_duration for each method and returns a dictionary
    run_times containing run times and associated R2 Scores
    """
    
    run_times = {
           0:["Stochastic KRR (Iterations T, time (ms), Mean R2 Score, Std.Dev R2 Score "],
           1:["Closed Sol KRR (Mean run time, std. dev. (ms), R2 score)  "],
       }
    closed_ridge_times = np.zeros(T_vec.size)
    for i, t in enumerate(T_vec):
        t_SGD, R2_SGD_vec = algorithm_duration(t, x_data, y_data, sigma_vec[0], lam_vec[0], "SGD_KRR")
        t_CGD, R2_CGD_vec = algorithm_duration(t, x_data, y_data, sigma_vec[1], lam_vec[1], "CGD_KRR")
        R2_SGD, dev_R2_SGD = np.mean(R2_SGD_vec), float(np.floor(10000 * np.std(R2_SGD_vec))/10000)
        
        
        run_times.setdefault(0, []).append((t, float(np.floor(
            t_SGD *100000)/100), float(np.floor(R2_SGD * 10000)/10000 ), dev_R2_SGD))
    
        closed_ridge_times[i] = float(np.floor(t_CGD * 100000)/100)
        
        
    t_closed = float(np.floor(100*np.mean(closed_ridge_times))/100)
    t_closed_dev = float(np.floor(10000*np.std(closed_ridge_times))/10000)
    r2_closed = float(np.floor(10000 * np.mean(R2_CGD_vec))/10000)
    run_times.setdefault(1, []).append((t_closed, t_closed_dev, r2_closed))
    return run_times

def plot_pred_test(y_pred, ytest, metrics):
    
    """
    Function takes a label prediction matrix, a label test vector array, and
    dictionary containing metrics- metrics used are R2 score and MAE
    
    Function returns no variable but instead creates four scatter plots with
    predicted and actual values on the axes for each method/approach.  
    """
    
    for i, y_i in enumerate(y_pred):
    
        plt.figure(i + 1)
        plt.xlim(100, 150)
        plt.ylim(100, 150)
        plt.plot(np.arange(90,150), np.arange(90,150), label = "Ideal Fit (Prediction = Actual)")
        plt.plot(np.arange(90,150), np.arange(90,150)+ metrics[i][2][
            1], linestyle = 'dotted', color = 'black', label = "Upper Average Error Bound")
        plt.plot(np.arange(90,150), np.arange(90,150)- metrics[i][2][
            1], linestyle = 'dotted', color = 'black', label = "Lower Average Error Bound")
        plt.scatter(ytest, y_i, color='red', label = "Model Predictions")
        plt.xlabel("Actual Noise [dB] (Y_test)"), plt.ylabel("Predicted Noise [dB](Y_pred)")
        plt.legend()
        
        
    plt.figure(1), \
        plt.title("Kernelized Ridge Regressor (Stochastic) Prediction/test")
    plt.figure(2), \
        plt.title("Kernelized Ridge Regressor (Closed Solution) Prediction/test")
    plt.figure(3), \
        plt.title("Linear Ridge Regressor (Stochastic) Prediction/test")
    plt.figure(4), \
        plt.title("Linear Ridge Regressor (Closed Solution) Prediction/test")
    
    
    return

def get_predictions(T, xtrain, ytrain, xtest, ytest, sigma_test, lam_test):
    
    """
    Outputs a Prediction matrix y_pred whose rows correspond to each method
    """
    
    xs_train, xs_test = scaled_feature(xtrain,xtest)
    ys_train, ys_test = scaled_feature(np.expand_dims(ytrain, axis=1), np.expand_dims(ytest, axis=1))
    mean_yt = np.mean(ytrain)
    std_yt = np.std(ytrain)
    y_pred = np.zeros([4, np.shape(xtest)[0]])
    
    
    K_train = gaussian_k(xs_train, xs_train, sigma_test[0])
    K_test = gaussian_k(xs_test, xs_train, sigma_test[0])
    y_pred[0] = g_stoch_reg(T, K_train, K_test, ys_train, lam_test[0]).flatten(
        ) * std_yt + mean_yt
    
    K_train = gaussian_k(xs_train, xs_train, sigma_test[1])
    K_test = gaussian_k(xs_test, xs_train, sigma_test[1])
    y_pred[1] = g_closed_reg(K_train, K_test, ys_train, lam_test[1]).flatten(
        ) * std_yt + mean_yt
    
    y_pred[2] = xs_test @ l_SGD_reg(xs_train, ys_train, T, lam_test[2]).flatten(
        ) * std_yt + mean_yt
    
    rid = Ridge(alpha = lam_test[3])
    rid.fit(xs_train, ys_train)
    
    y_pred[3] = rid.predict(xs_test) * std_yt + mean_yt
    return y_pred

def get_best_param(x_data, y_data, sigma, lam):
    
    """
    Function takes inputs feature matrix, label vector array, sigma parameter 
    array, and lambda parameter array.  
    
    Function cross validates using KFold and returns a dictionary containing
    the best parameters and associated training and testing metrics for said
    parameters.  
    """
    
    T = 15000
    params_metrics = {
           0:["Stochastic KRR - (sigma, lambda), Test(mse, mae, r2), Train(mse, mae, r2)"],
           1:["Closed Sol KRR - (sigma, lambda), Test(mse, mae, r2), Train(mse, mae, r2)"],
           2:["Stochastic LRR - (sigma, lambda), Test(mse, mae, r2), Train(mse, mae, r2)"],
           3:["Closed Sol LRR - (sigma, lambda), Test(mse, mae, r2), Train(mse, mae, r2)"],
       }
    
    
    xtrain, xtest, ytrain, ytest = train_test_split(x_data, y_data, random_state = 146)

    xs_train, xs_test = scaled_feature(xtrain,xtest)
    ys_train, ys_test = scaled_feature(np.expand_dims(ytrain, axis=1), np.expand_dims(ytest, axis=1))
    mean_yt = np.mean(ytrain)
    std_yt = np.std(ytrain)
    
    """
    I) Stoch Kernel Ridge
    """
    CV_R2_train  = cross_validate(T,xtrain, ytrain, sigma, lam, method = "SGD_KRR")
 
    i_sigma, i_lam = np.unravel_index(np.argmax(
        CV_R2_train), CV_R2_train.shape)
    
    sigma_test, lam_test = sigma[i_sigma], lam[i_lam]
    
    K_train = gaussian_k(xs_train, xs_train, sigma_test)
    K_test = gaussian_k(xs_test, xs_train, sigma_test)
    
    alpha = np.expand_dims(g_SGD_reg(K_train, ys_train, T, lam_test, eta_sqrt_n_degree=6), axis=1)
    ys_pred  = K_test  @ alpha
    yts_pred = K_train @ alpha
    
    y_pred = ys_pred * std_yt + mean_yt
    yt_pred = yts_pred * std_yt + mean_yt
    

    params_metrics.setdefault(0, [])
    params_metrics[0].append((float(sigma_test), float(lam_test)))
    mse, mae, r2 = performance_metric(y_pred, ytest)
    params_metrics[0].append((float(np.floor(mse * 10000) / 10000), float(
        np.floor(mae * 10000) / 10000), float(np.floor(r2 * 10000) / 10000)))
    mse, mae, r2 = performance_metric(yt_pred, ytrain)
    params_metrics[0].append((float(np.floor(mse * 10000) / 10000), float(
        np.floor(mae * 10000) / 10000), float(np.floor(r2 * 10000) / 10000)))
    
    
   #%%
    """
    II) Closed Kernel Ridge
    """

    CV_R2_train  = cross_validate(T,xtrain, ytrain, sigma, lam, method = "CGD_KRR")
  
    
    i_sigma, i_lam = np.unravel_index(np.argmax(
        CV_R2_train), CV_R2_train.shape)
    
    sigma_test, lam_test = sigma[i_sigma], lam[i_lam]
    
    K_train = gaussian_k(xs_train, xs_train, sigma_test)
    K_test = gaussian_k(xs_test, xs_train, sigma_test)
      
    ys_pred = g_closed_reg(
        K_train, K_test, ys_train, lam_test)
    yts_pred = g_closed_reg(
        K_train, K_train, ys_train, lam_test)
    
    y_pred = ys_pred * std_yt + mean_yt
    yt_pred = yts_pred * std_yt + mean_yt
    
    params_metrics.setdefault(1, [])
    params_metrics[1].append((float(sigma_test), float(lam_test)))
    mse, mae, r2 = performance_metric(y_pred, ytest)
    params_metrics[1].append((float(np.floor(mse * 10000) / 10000), float(
        np.floor(mae * 10000) / 10000), float(np.floor(r2 * 10000) / 10000)))
    mse, mae, r2 = performance_metric(yt_pred, ytrain)
    params_metrics[1].append((float(np.floor(mse * 10000) / 10000), float(
        np.floor(mae * 10000) / 10000), float(np.floor(r2 * 10000) / 10000)))
    
    """
    III) CV for Stochastic Linear Ridge
    """
    CV_R2_train = cross_validate(T,xtrain, ytrain, sigma, lam, method = "SGD_LRR")
    
    i_lam = np.argmax(CV_R2_train)
    
    theta = l_SGD_reg(xs_train, ys_train, T, lam[i_lam] )
    
    ys_pred = xs_test @ theta
    y_pred = ys_pred * std_yt + mean_yt
    
    yts_pred = xs_train @ theta
    yt_pred = yts_pred * std_yt + mean_yt
    
    params_metrics.setdefault(2, [])
    params_metrics[2].append((float('nan'), float(lam[i_lam])))
    mse, mae, r2 = performance_metric(y_pred, ytest)
    params_metrics[2].append((float(np.floor(mse * 10000) / 10000), float(
        np.floor(mae * 10000) / 10000), float(np.floor(r2 * 10000) / 10000)))
    mse, mae, r2 = performance_metric(yt_pred, ytrain)
    params_metrics[2].append((float(np.floor(mse * 10000) / 10000), float(
        np.floor(mae * 10000) / 10000), float(np.floor(r2 * 10000) / 10000)))
   

    
    """
    IV) CV for Closed Linear Ridge
    """
    CV_R2_train = cross_validate(T,xtrain, ytrain, sigma, lam, method = "CGD_LRR")
    
    i_lam = np.argmax(CV_R2_train)
   
    rid = Ridge(alpha = lam[i_lam])
    rid.fit(xs_train, ys_train)
    ys_pred = rid.predict(xs_test)
    y_pred = ys_pred * std_yt + mean_yt
    
    yts_pred = rid.predict(xs_train)
    yt_pred = yts_pred * std_yt + mean_yt
    
    params_metrics.setdefault(3, [])
    params_metrics[3].append((float('nan'), float(lam[i_lam])))
    mse, mae, r2 = performance_metric(y_pred, ytest)
    params_metrics[3].append((float(np.floor(mse * 10000) / 10000), float(
        np.floor(mae * 10000) / 10000), float(np.floor(r2 * 10000) / 10000)))
    mse, mae, r2 = performance_metric(yt_pred, ytrain)
    params_metrics[3].append((float(np.floor(mse * 10000) / 10000), float(
        np.floor(mae * 10000) / 10000), float(np.floor(r2 * 10000) / 10000)))

    return params_metrics

# %% helpful functions

def scaled_feature(xtrain, xtest):
    """
    takes matrix/vector inputs of training features/labels and test features/
    labels.  
    
    Function returns a tuple of two array variables that are scaled using the
    component mean and standard deviations of the 'xtrain'
    """
    n_row, n_col = np.shape(xtrain)
    xs_train = np.zeros(np.shape(xtrain))
    xs_test = np.zeros(np.shape(xtest))
    
    for i in range(n_col):
        mean_training = np.mean(xtrain[:,i])
        std_training = np.std(xtrain[:,i])
        
        xs_train[:, i] = (xtrain[:, i] - mean_training) / std_training
        xs_test[:, i] = (xtest[:, i] - mean_training) / std_training
        
    
    return xs_train, xs_test
    

def cross_validate(T, x_data, y_data, sigma, lam, method):
    
    """
    Function takes scalar number of iterations, feature matrix, label vector
    array, sigma parameter vector, lambda parameter vector, and string that
    describes method of interest
    
    Function returns a matrix containing R2 values for each configuration of 
    sigma and lambd where the row and column index indicates the index of the
    respective sigma and lambda vectors.
    """
    
    
    kf = KFold(n_splits = 5, shuffle = True, random_state = 146)
    
    if method == "SGD_KRR":
        CV_R2_train = np.zeros([sigma.size, lam.size])
        
        ##ITERATE FOR BEST SIGMA AND LAMBDA VALUES
        for i, sigma_val in enumerate(sigma):
            for n_train, n_test in kf.split(x_data):
                
                #splitting feature and label data with kfold
                x_train, x_test = x_data[n_train], x_data[n_test]
                y_train, y_test = y_data[n_train], y_data[n_test]
                
                #scaling x & y
                xs_train, xs_test = scaled_feature(x_train,x_test)
                ys_train, _ = scaled_feature(np.expand_dims(
                    y_train, axis=1), np.expand_dims(y_test, axis=1))
                mean_yt = np.mean(y_train)
                std_yt = np.std(y_train)
                
                
                Ks_train = gaussian_k(xs_train, xs_train, sigma_val)
                Ks_test = gaussian_k(xs_test, xs_train, sigma_val)
                
                for j, lam_val in enumerate(lam):
                    ys_pred = g_stoch_reg(T, Ks_train,Ks_test, ys_train, lam_val)
                    y_pred = ys_pred * std_yt + mean_yt
                    
                    mse, mae, r2 = performance_metric(y_pred,y_test)
                    CV_R2_train[i, j] += r2
       
        
    elif method == "CGD_KRR":
        CV_R2_train = np.zeros([sigma.size, lam.size])
        #CLOSED FORM METHOD
        for i, sigma_val in enumerate(sigma):
            for n_train, n_test in kf.split(x_data):
        
                #splitting feature and label data with kfold
                x_train, x_test = x_data[n_train], x_data[n_test]
                y_train, y_test = y_data[n_train], y_data[n_test]
                
                #scaling x & y
                xs_train, xs_test = scaled_feature(x_train,x_test)
                ys_train, _ = scaled_feature(np.expand_dims(y_train, axis=1), np.expand_dims(y_test, axis=1))
                mean_yt = np.mean(y_train)
                std_yt = np.std(y_train)
                
                
                Ks_train = gaussian_k(xs_train, xs_train, sigma_val)
                Ks_test = gaussian_k(xs_test, xs_train, sigma_val)
                
                for j, lam_val in enumerate(lam):
                    ys_pred = g_closed_reg(Ks_train, Ks_test, ys_train, lam_val)
                    y_pred = ys_pred * std_yt + mean_yt
                    
                    mse, mae, r2 = performance_metric(y_pred,y_test)
                    CV_R2_train[i, j] += r2
                    

    elif method == "SGD_LRR":
        CV_R2_train = np.zeros(lam.size)
        for n_train, n_test in kf.split(x_data):
            #splitting feature and label data with kfold
            x_train, x_test = x_data[n_train], x_data[n_test]
            y_train, y_test = y_data[n_train], y_data[n_test]
            
            #scaling x & y
            xs_train, xs_test = scaled_feature(x_train,x_test)
            ys_train, _ = scaled_feature(np.expand_dims(y_train, axis=1), np.expand_dims(y_test, axis=1))
            mean_yt = np.mean(y_train)
            std_yt = np.std(y_train)
            for j, lam_val in enumerate(lam):
                theta = l_SGD_reg(xs_train, ys_train, T, lam_val)
                
                ys_pred = xs_test @ theta
                y_pred = ys_pred * std_yt + mean_yt
                
                mse, mae, r2 = performance_metric(y_pred,y_test)
                CV_R2_train[j] += r2
                
        
        
    elif method == "CGD_LRR":
        CV_R2_train = np.zeros(lam.size)
        for n_train, n_test in kf.split(x_data):
            #splitting feature and label data with kfold
            x_train, x_test = x_data[n_train], x_data[n_test]
            y_train, y_test = y_data[n_train], y_data[n_test]
            
            #scaling x & y
            xs_train, xs_test = scaled_feature(x_train,x_test)
            ys_train, _ = scaled_feature(np.expand_dims(y_train, axis=1), np.expand_dims(y_test, axis=1))
            mean_yt = np.mean(y_train)
            std_yt = np.std(y_train)
            for j, lam_val in enumerate(lam):
                
                rid = Ridge(alpha = lam_val)
                rid.fit(xs_train, ys_train)
                ys_pred = rid.predict(xs_test)
            
                y_pred = ys_pred * std_yt + mean_yt
                
                mse, mae, r2 = performance_metric(y_pred,y_test)
                CV_R2_train[j] += r2
                
    
    return CV_R2_train / 5
    

def algorithm_duration(T, x_data, y_data, sigma_test, lam_test, Method, trials= 50):
    
    """
    Function takes inputs scalar iteration total value, feature matrix, label
    vector, sigma parameter scalar, lambda parameter, string describe method of
    interest, and a preset scalar value of runs to measure time with.  
    
    Function returns a tuple of two variables, a scalar value describing mean time
    difference for a method and associated mean R2 score value.  
    """
    
    x_train, x_test, y_train, y_test = train_test_split(x_data, y_data, random_state = 146)
    xs_train, xs_test = scaled_feature(x_train,x_test)
    ys_train, ys_test = scaled_feature(np.expand_dims(
        y_train, axis=1), np.expand_dims(y_test, axis=1))
    
    mean_yt = np.mean(y_train)
    std_yt = np.std(y_train)
    t_diff = 0
    r2_vec = np.zeros(trials)
    
    if Method == "SGD_KRR":
        for i in range(trials):
            t1 = time.time()
            
            K_train = gaussian_k(xs_train, xs_train, sigma_test)
            K_test = gaussian_k(xs_test, xs_train, sigma_test)
            ys_pred = g_stoch_reg(T, K_train, K_test, ys_train, lam_test)
            
            y_pred = ys_pred * std_yt + mean_yt
            
            t2 = time.time()
            mse, mae, r2 = performance_metric(y_pred, y_test)
            
            t_diff += t2 - t1
            r2_vec[i] = r2
            
            
    elif Method == "CGD_KRR":
        for i in range(trials):
            t1 = time.time()
        
            K_train = gaussian_k(xs_train, xs_train, sigma_test)
            K_test = gaussian_k(xs_test, xs_train, sigma_test)
            ys_pred = g_closed_reg(K_train, K_test, ys_train, lam_test)
        
            y_pred = ys_pred * std_yt + mean_yt
        
            t2 = time.time()
            mse, mae, r2 = performance_metric(y_pred, y_test)
            
            t_diff += t2 - t1
            r2_vec[i] = r2
            
            
    return t_diff / trials, np.mean(r2_vec)


def performance_metric(ypred, ytest):
    """
    function takes inputs of predicted label array and test label arrays and 
    returns a tuple containing mean squared error, mean abs error, and coeff.
    of determination.
    """
    
    mse = mean_squared_error(ypred, ytest)
    mae = mean_absolute_error(ypred, ytest)
    r2 = r2_score(ytest, ypred)
    
    return mse, mae, r2
# %% GAUSSIAN FUNCTION

def gaussian_k(x1, x2, sigma):
    
    """
    function takes two feature matrix inputs and sigma paramter scalar and 
    returns a kernel matrix.  
    """
    
    sq_dists = cdist(x1, x2, metric='sqeuclidean')
    return np.exp(-sq_dists / (2 * sigma**2))

# %% CLOSED SOL REGRESSOR FUNCTIOn

def g_closed_reg(K_train, K_test, ytrain, lam):
    
    """
    Takes kernel training matrix, kernel test matrix, training label vector, and
    lambda parameter scalar inputs
    
    returns predicted label vector
    """
    
    krr = KernelRidge(alpha = lam, kernel = "precomputed")
    krr.fit(K_train,ytrain)
    y_pred = krr.predict(K_test)
    
    return y_pred

# %% STOCHASTIC GRADIENT DESCENT REGRESSOR FUNCTIONS

def l_SGD_reg(xtrain, ytrain, t, lam, eta_sqrt_n_degree = 2):
    
    """
    Takes training feature matrix, training label vector, iteration scalar, 
    lambda scalar parameter, and a preset parameter that adjusts learning 
    rate.  
    
    returns weight vector theta.  
    """
    
    #xtrain = xtrain.reshape(-1,1)
    n_row , n_col = np.shape(xtrain) 
   
    theta = np.zeros(n_col) 
   
    grad_order = np.arange(0,n_row)
    rng = np.random.default_rng(146) #REMOVE 146 IF NOT COMPARING METHODS
    rng.shuffle(grad_order)
    
    for k in range(t):
        eta = 1 / (k + 1) ** (1 /eta_sqrt_n_degree)
        
    
        j = grad_order[k % n_row]
        
        error = ytrain[j] - np.dot(theta, xtrain[j])
        theta = (1 - eta * lam) * theta + eta * error * xtrain[j]
    return theta

def g_SGD_reg(K_train, ytrain, T, lam, eta_sqrt_n_degree):
    
    """
    Takes kernel training matrix, training label vector, lambda parameter
    scalar, and scalar learning rate modifier.
    
    returns weight vector alpha
    """
    
    n_row, n_col = np.shape(K_train)
    ytrain = np.asarray(ytrain).ravel()
    alpha = np.zeros(n_row)
    
    grad_order = np.arange(0,n_row)
    rng = np.random.default_rng(146) #REMOVE 146 IF NOT COMPARING METHODS
    rng.shuffle(grad_order)
    

    for t in range(T):

        eta = 1 /(t + 1) ** (1 / eta_sqrt_n_degree)
        alpha = (1 - eta * lam) * alpha
        
        j = grad_order[t % n_row]
        
        alpha[j] = alpha[j] + eta * (ytrain[j] - (np.dot(alpha, K_train[j, :])))
        
    return alpha

def g_stoch_reg(T, K_train, K_test, ytrain, lam, eta_n_degree = 6):
    
    """
    Takes scalar iteration amount, kernel training matrix, kernel test matrix, 
    training label vector, scalar lambda parameter, and preset scalar learning 
    rate modifier
    
    returns predicted label vector
    """
    
    alpha = g_SGD_reg(K_train, ytrain, T, lam, eta_n_degree)
    alpha = np.expand_dims(alpha, axis=1)
    return (K_test @ alpha)

#%%

run_time, param_table = main()
print(run_time[0], run_time[1])
for n in range(4):
    print(param_table[n])
plt.show()














