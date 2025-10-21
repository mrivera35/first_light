#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 11 15:43:07 2025

@author: mattrivera
"""

import pandas as pd
import numpy as np
import glob
from first_light.materials.adsorbates import physical_constants as apc



def antoine(adsorbate,temp):
    """
    Returns saturation pressure of a given adsorbate at a given temp

    Parameters
    ----------
    adsorbate : str
        Adsorbate name
    temp : float
        Desired temp

    Returns
    -------
    psat : float
        Saturation pressure in bar at that temp

    """
    if adsorbate not in apc.ANTOINE.keys():
        print(f'The adsorbate you entered is either not present or under a different name. Available adsorbates are: {list(apc.ANTOINE.keys())}')
    else:
        ads_coeff_dict = apc.ANTOINE[adsorbate]
        # Find which temp range is closest to the input temperature
        diffs = []
        for i in range(len(ads_coeff_dict['bounds'])):
            diffs.append(abs(temp - np.mean(ads_coeff_dict['bounds'][i])))
        ant_coeffs = ads_coeff_dict['values'][np.argmin(diffs)]
        psat = 10**(ant_coeffs[0] - ant_coeffs[1]/(temp-ant_coeffs[2]))
        return psat
    

def p_to_bar(in_units, adsorbate, temp, pvals):
    """
    Converts a list of pressure values from the input values to bar

    Parameters
    ----------
    in_units : str
        Units of the input pressure values
    adsorbate : str
        Adsorbate identity to use if in_units is relative pressure or humidity
    temp : float
        Measurement temp if Antoine eqn is required
    pvals : np.array
        Input pressure values

    Returns
    -------
    p_bar : lnp.array
        List of the pressure values converted to bar

    """
    units = ['pa','kpa','torr','mbar','atm','mmhg','rh','p/p0','p/psat','p/p_sat']
    in_units.lower()
    in_units.replace(' ','')
    if 'pa' in in_units:
        if 'kpa' in in_units:
            p_bar = pvals*0.01
            return p_bar
        elif 'mpa' in in_units:
            p_bar = pvals*10
            return p_bar
        else:
            p_bar = pvals*10**-5
            return p_bar

    elif 'torr' in in_units:
        p_bar = pvals*0.001333222
        return p_bar

    elif 'mbar' in in_units:
        p_bar = pvals*0.001
        return p_bar

    elif 'atm' in in_units:
        p_bar = pvals*1.01325
        return p_bar

    elif 'mmhg' in in_units:
        p_bar = pvals*0.001333222
        return p_bar
    
    elif 'psia' in in_units:
        p_bar = pvals*0.0689476
        return p_bar
    
    elif 'psig' in in_units:
        p_bar = (pvals+14.7)*0.0689476
        return p_bar
    
    elif any([x in in_units for x in ['rh', 'relativehumidity','%rh','p/p0','rp','relativepressure','p/psat','p/p_sat']]):      
        # Alot of people tend to put p/p0 for gases when they don't actually report 
        # the relative pressure because they're idiots. They mean bar. If they report
        # p/p0 for a gas besides n2 at 77K it's almost always misreporting. They do 
        # usually measure+report in p/p0 for species that are liquid at room temp.
        if adsorbate in apc.GASES:
            return pvals
        else:
            psat = antoine(adsorbate,temp)
            if np.max(pvals) < 1.5:
                p_bar = pvals*psat
            else:
                p_bar = pvals/100 * psat
            return p_bar
    
    elif 'bar' in in_units:
        return pvals

    else:
        print(f'Pressure units not found. Available conversions are: {units}')
        return None
    

def p_to_rel_p(adsorbate, temp, pvals):
    """
    Converts input pressure values to relative pressure

    Parameters
    ----------
    adsorbate : str
        Adsorbate identity 
    temp : float
        Measurement temp 
    pvals : np.array
        Input pressure values. Assumed to be in bar

    Returns
    -------
    rp : np.array
        Input pressure follows converted to relative pressure using the antoine function

    """
    psat = antoine(adsorbate,temp)
    rp = pvals/psat
    return rp


def uptake_to_mmolg(in_units, adsorbate, uvals):
    """
    Converts in_units to mmol/g

    Parameters
    ----------
    in_units : str
        Units of the input uptake values
    adsorbate : str
        Adsorbate identity to use MW required
    uvals : np.array
        Input uptake values

    Returns
    -------
    u_out : np.array
        Uptake units converted to mmol/g

    """
    
    units = ['cm^3/g','cm3/g','ml/g','cc/g','cc_stp/g','v_stp/g','wt%','mg/g','kg/m3']
    in_units.lower()
    in_units.replace(' ','')
    if any([x in in_units for x in ['cm^/g','cm3/g','ml/g','cc/g','cc_stp/g','v_stp/g','cc/cc']]):
        u_out = uvals/22.4 #Assumes ideal gas
        return u_out
    elif any([x in in_units for x in ['wt%','weight%','%']]):
        u_out = uvals/apc.MOLECULAR_WEIGHT[adsorbate]*10
        return u_out
    elif 'g/g' in in_units:
        u_out = uvals/apc.MOLECULAR_WEIGHT[adsorbate]
        return u_out
    elif 'mg/g' in in_units:
        u_out = uvals/apc.MOLECULAR_WEIGHT[adsorbate]
        return u_out
    elif 'kg/m3' in in_units:
        u_out = uvals/apc.MOLECULAR_WEIGHT[adsorbate] #Assumes adsorbent has a density of 1 g/cm3
        return u_out
    elif any([x in in_units for x in ['mmol/g','mol/kg','mmolg']]):
        return uvals
    else:
        print(f'Uptake units not found. Available conversions are: {units}')
        return None

        