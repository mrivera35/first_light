#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 22 11:17:33 2025

@author: mattrivera
"""

import torch
import torch.nn as nn

import itertools
import numpy as np

from first_light.utils import isotherm_unit_converter as iuc




class MAPE(nn.Module):
    def __init__(self, epsilon=1e-8):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, y_pred, y_true):
        return torch.mean(torch.abs((y_pred - y_true) / (y_true + self.epsilon)))



class LogCoshRelativeLoss(nn.Module):
    def __init__(self, epsilon=1e-8):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, y_pred, y_true):
        rel_error = (y_pred - y_true) / (y_true + self.epsilon)
        return torch.mean(torch.log(torch.cosh(rel_error)))



class RelativeSquaredErrorLoss(nn.Module):
    def __init__(self, epsilon=1e-8):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, y_pred, y_true):
        return torch.mean(((y_pred - y_true) ** 2) / (y_true ** 2 + self.epsilon))


class InverseMSE(nn.Module):
    def __init__(self,epsilon=1e-8):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, y_pred, y_true):
        return torch.sum((torch.pow(y_pred+self.epsilon,-1) - torch.pow(y_true+self.epsilon,-1)) ** 2)



class PseudoHuberLoss(nn.Module):
    def __init__(self, delta=1.0, reduction='mean'):
        """
        Args:
            delta (float): Controls the transition point between L2 and L1 behavior.
            reduction (str): 'mean', 'sum', or 'none'.
        """
        super(PseudoHuberLoss, self).__init__()
        self.delta = delta
        self.reduction = reduction

    def forward(self, input, target):
        """
        Args:
            input (Tensor): Predicted values.
            target (Tensor): Ground truth values.
        Returns:
            Tensor: Computed Pseudo-Huber loss.
        """
        residual = input - target
        delta_sq = self.delta ** 2
        loss = delta_sq * (torch.sqrt(1 + (residual / self.delta) ** 2) - 1)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'none':
            return loss
        else:
            raise ValueError(f"Invalid reduction type: {self.reduction}")
            

class ChemPotentialEquality(nn.Module):
    """
    Finds the mean squared error between the chemical potential of the gas 
    (ln(gamma_g*P/P_sat)) where gamma_g is the activity coefficient of the gas,
    and the chemical potential of the adsorbate in the adsorbed phase (ln(x*c_l))
    where x is equivalent to the activity coeff of the adsorbate in the sorbed phase
    divided by an arbitrary reference state (assumed magnitude of 1). Expects a 
    shape [2,] parameter set where x is the first element and gamma_g the second. 
    Inputs are the adsorbate name, pressure in bar, temp in K, and uptake in mmol/g.
    """
    def __init__(self):
        super().__init__()

    def forward(self, predictions, species, p, T, uptake):
        # predictions shape: [batch, 2]
        x = predictions[:, 0]      # adsorbed activity coeff proxy
        gamma_g = predictions[:, 1]  # gas phase activity coeff proxy
        
        psat_vals = []
        for i, sp in enumerate(species):  # species is list of names
            psat_vals.append(iuc.antoine(sp, float(T[i].item())))
        psat = torch.tensor(psat_vals, dtype=torch.float32, device=predictions.device)
        
        chem_pot_gas = torch.log(gamma_g * p / psat)
        chem_pot_adsorbent = torch.log(x * uptake)
        
        loss = torch.mean((chem_pot_adsorbent - chem_pot_gas) ** 2)
        return loss

   
    
class ThermoHybridLoss(nn.Module):
    """
    Combines supervised MSE on uptake with physics-informed chemical potential matching.
    Model must output a dict with keys: {"x", uptake_pred"}.
    Enforces (x * uptake_pred * R * T / p^2) ≈ 1. p units must be bar. T units must be K.

    """
    def __init__(self, alpha=0.5):
        super().__init__()
        self.alpha = alpha
        self.mse = nn.MSELoss(reduction="mean")

    def forward(self, predictions, species, p, T, uptake, mask=None):
        """
        predictions: dict with {"x": [B], "uptake_pred": [B,L]}
        species: list or tensor of species IDs (len B)
        p: [B,L] pressures
        T: [B,1] or [B] temperatures
        uptake: [B,L] target uptake
        mask: [B,L] padding mask (1=valid, 0=padding)
        """

        # --- unpack ---
        x = predictions["x"]          # [B]
        uptake_pred = predictions["uptake_pred"]  # [B,L]

        # --- supervised MSE ---
        if mask is not None:
            mse = ((uptake_pred - uptake) ** 2) * mask.float()
            supervised_loss = mse.sum() / mask.float().sum()
        else:
            supervised_loss = self.mse(uptake_pred, uptake)

        # --- physics-informed part ---
        x_b = x.unsqueeze(1).expand_as(p)

        diff = ((x_b * uptake_pred * 0.08314*10**-3 * T / p**2) - 1) ** 2
        if mask is not None:
            diff = diff * mask.float()
            physics_loss = diff.sum() / mask.float().sum()
        else:
            physics_loss = diff.mean()

        # --- weighted combination ---
        return self.alpha * supervised_loss + (1 - self.alpha) * physics_loss


class ThermoLoss(nn.Module):
    """
    Physics-informed consistency loss for DKL models.
    Enforces (x * uptake_pred * R * T / p^2) ≈ 1. p units must be bar.
    T units must be K. Derived assuming gas phase is ideal
    """
    def __init__(self):
        super().__init__()

    def forward(self, predictions, p, T, mask=None):
        x = predictions["x"]          # [B]
        uptake_pred = predictions["uptake_pred"]  # [B,L]
        x_b = x.unsqueeze(1).expand_as(p)

        diff = ((x_b * uptake_pred * 0.08314*10**-3 * T / p**2) - 1) ** 2
        if mask is not None:
            diff = diff * mask.float()
            physics_loss = diff.sum() / mask.float().sum()
        else:
            physics_loss = diff.mean()
        return physics_loss
