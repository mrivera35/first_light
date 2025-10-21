#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr 24 14:30:43 2025

@author: mattrivera
"""
import numpy as np
from scipy.optimize import curve_fit
from scipy.optimize import Bounds



# Define a 3D Gaussian function
def gaussian_3d(coords, sigma_x, sigma_y, sigma_z, amplitude,x_center,y_center,z_center):
    """
    Defines a 3D Gaussian function.

    Parameters
    ----------
    coords : tuple
        A tuple containing three arrays (x, y, z) representing the coordinates
    sigma_x : float
             The standard deviation along the x-axis.
    sigma_y : float
        The standard deviation along the y-axis.
    sigma_z : float
        The standard deviation along the z-axis.
    amplitude : float
        Amplitude multiplier for the curve
    x_center : float
        X-coordinate of the curve mean
    y_center : float
        Y-coordinate of the curve mean
    z_center : float
        Z-coordinate of the curve mean

    Returns:
        numpy.ndarray: An array representing the Gaussian values at the given coordinates.
    """
    x = coords[:,0]
    y = coords[:,1]
    z = coords[:,2]

    return amplitude * np.exp(
        -((x - x_center)**2 / (2 * sigma_x**2) +
          (y - y_center)**2 / (2 * sigma_y**2) +
          (z - z_center)**2 / (2 * sigma_z**2))
    )


def gaussian_3d_jacobian(coords, sigma_x, sigma_y, sigma_z, amplitude,x_center,y_center,z_center):
    """
    Defines Jacobian of a 3D Gaussian function with respect to the sigmas

    Parameters
    ----------
    coords : tuple
        A tuple containing three arrays (x, y, z) representing the coordinates
    sigma_x : float
             The standard deviation along the x-axis.
    sigma_y : float
        The standard deviation along the y-axis.
    sigma_z : float
        The standard deviation along the z-axis.
    amplitude : float
        Amplitude multiplier for the curve
    x_center : float
        X-coordinate of the curve mean
    y_center : float
        Y-coordinate of the curve mean
    z_center : float
        Z-coordinate of the curve mean

    Returns:
        numpy.ndarray: An array representing the Jacobian of the Gaussian with 
        respect to the sigma value along each axis
    """
    x = coords[:,0]
    y = coords[:,1]
    z = coords[:,2]
    exponent = (-((x - x_center)**2 / (2 * sigma_x**2) + (y - y_center)**2 / (2 * sigma_y**2) + (z - z_center)**2 / (2 * sigma_z**2)))
    d_sigma_x = amplitude * np.exp(exponent) * sigma_x**-3 * (x - x_center)**2
    d_sigma_y = amplitude * np.exp(exponent) * sigma_y**-3 * (y - y_center)**2
    d_sigma_z = amplitude * np.exp(exponent) * sigma_z**-3 * (z - z_center)**2

    return np.array([d_sigma_x, d_sigma_y, d_sigma_z]).T



def fit_gaussian_3d(coords,amplitude,x_center,y_center,z_center, density_data, p0=None):
    """
    Fits a 3D Gaussian to the given density data.

    Parameters
    ----------
    coords : np.array
        Array containing three arrays (x, y, z) representing the coordinates
    amplitude : float
        Amplitude multiplier for the curve
    x_center : float
        X-coordinate of the curve mean
    y_center : float
        Y-coordinate of the curve mean
    z_center : float
        Z-coordinate of the curve mean
    density_data : numpy.ndarray
        An array of density values corresponding to the coordinates.
    p0 : list, optional
        Initial guess for the parameters. Defaults to None.

    Returns:
        tuple: A tuple containing:
            - popt (numpy.ndarray): Optimal values for the parameters.
            - pcov (numpy.ndarray): The estimated covariance of popt.
    """
    popt = np.zeros((3,1))
    
    bounds = Bounds([10**-6,10**-6,10**-6],
              [np.inf,np.inf,np.inf])      
    
    if p0 is None:
        loss = 10**10
        for a in np.logspace(-5,3,8):
            for b in np.logspace(-5,3,8):
                for c in np.logspace(-5,3,8):
                    p0 = [a,b,c]
                    # Some guesses are bad and no parameters will be found. Try loop
                    # prevents a RuntimeError out that stops the code
                    try:                    
                        trial_popt, trial_pcov = curve_fit(f=
                            lambda coords,sigma_x,sigma_y,sigma_z: gaussian_3d(coords,
                                                                                sigma_x,
                                                                                sigma_y,
                                                                                sigma_z,
                                                                                amplitude,
                                                                                x_center,
                                                                                y_center,
                                                                                z_center),
                            xdata=coords,ydata=density_data, p0=p0, bounds=bounds, 
                            jac=lambda coords,sigma_x,sigma_y,sigma_z: gaussian_3d_jacobian(coords,
                                                                                            sigma_x,
                                                                                            sigma_y,
                                                                                            sigma_z,
                                                                                            amplitude,
                                                                                            x_center,
                                                                                            y_center,
                                                                                            z_center)
                            )
                        voxel_fit = gaussian_3d(coords, trial_popt[0],trial_popt[1],trial_popt[2],amplitude,x_center,y_center,z_center)
                        trial_loss = np.sum((density_data-voxel_fit)**2)
                        
                        if trial_loss < loss:
                            popt = trial_popt
                            pcov = trial_pcov
                            loss = trial_loss
                    except:
                        continue
        
    else:
        popt, pcov = curve_fit(f=
            lambda coords,sigma_x,sigma_y,sigma_z: gaussian_3d(coords,
                                                                sigma_x,
                                                                sigma_y,
                                                                sigma_z,
                                                                amplitude,
                                                                x_center,
                                                                y_center,
                                                                z_center),
            xdata=coords,ydata=density_data, p0=p0, bounds=bounds, 
            jac=lambda coords,sigma_x,sigma_y,sigma_z: gaussian_3d_jacobian(coords,
                                                                            sigma_x,
                                                                            sigma_y,
                                                                            sigma_z,
                                                                            amplitude,
                                                                            x_center,
                                                                            y_center,
                                                                            z_center)
            )
        
    return popt, pcov
