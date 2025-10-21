#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr 10 14:51:44 2025

@author: mattrivera
"""

from typing import List, Optional
import numpy as np
import pandas as pd
import itertools
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp

from first_light.utils import stats
from first_light.utils.atomic import COVALENT_RADII as cr
from first_light.utils.geometry import distance




class EDensity():
    """
    Object to hold an electron charge density over a 3D volume.
    Can be read from .txt, ChargeMol format .xyz file types. The primary use of this object is to
    convert an amorphous electron density into a series of parameterized Gaussians
    over a defined 3D grid, with one Gaussian estimating each voxel
    """
    def __init__(self, grid_n, box_lengths, name='e_density'):
        # n voxels along x,y,z dimensions
        self.grid_n = grid_n
        # Total volume length across each dimension in Angstrom
        self.box_lengths = box_lengths
        # Voxel length along each dimension
        self.voxel_lengths = [box_lengths[i]/grid_n[i] for i in range(3)]
        # Name
        self.name = name
        # Holder for electron coordinates and density        
        self.distribution = np.array(0)
        # Holder for the center of mass
        self.com: Optional[List[float]] = None
        # Holder for the average voxel e-density grid
        self.avg_grid = None
        # Holder for the max voxel e-density grid
        self.max_grid = None
        # Holder for the Gaussian grid
        self.gaussian_grid = None
        # Holder for the Gaussian covariance matrix
        self.cov_grid = None
        # Holder for the Gaussian estimate recreation of the density distribution
        self.gaussian_density_hat = None
        # General dict for any other information that may be useful
        self.other = {}
        
    def calc_center_of_mass(self):
        """
        Calculates the center of mass of the electron density

        Parameters
        ----------
    
        Returns
        -------
        center : tuple
            Coordinates of the center of mass of the molecule. Shape is (3,)
    
        """
        total_d = np.sum(self.distribution[:,3])
        x_numerator = 0
        y_numerator = 0
        z_numerator = 0
        for i in range(len(self.distribution)):    
            x_numerator += self.distribution[i,3] * self.distribution[i,0]
            y_numerator += self.distribution[i,3] * self.distribution[i,1]
            z_numerator += self.distribution[i,3] * self.distribution[i,2]
        
        center = (float(x_numerator/total_d), float(y_numerator/total_d), float(z_numerator/total_d))
        return center
      
    
    def center_edensity(self):
        """
        Move the center of mass of the e density to the origin

        Returns
        -------
        None.

        """
        self.distribution[:,:3] = self.distribution[:,:3] - self.calc_center_of_mass()



    def compare_voxel_fit(self, fit_type, vmin=None, vmax=None, sparse=False):
        """
        Creates two graphs comparing the original electron density distribution
        with a recreation from the voxel fits to see how well they fit the data
        
        
        Parameters
        ----------
        fit_type : str
            Which type of fit to compare. Valid values are 'gaussian', 'avg', 'max'
        vmax : float
            Minimum density value to show in the plot. Removing some of the lower
            values can help visualization in the higher density areas. Default 
            is None
        vmax : float
            Maximum density value to show in the plot. Can be adjusted since
            a few large values can make the scaling look weird. Default is None
        sparse : Bool
            Whether to only plot every 20th point to visualize the interior of 
            the distribution better. Default is False

        Returns
        -------
        None.

        """
        if fit_type == 'gaussian':
            if self.gaussian_grid is None:
                print('Gaussian grid has not been calculated yet. Cannot compare.')
                return
            else:
                fit_x_coord = self.gaussian_density_hat[:,0]
                fit_y_coord = self.gaussian_ensity_hat[:,1]
                fit_z_coord = self.gaussian_density_hat[:,2]
                d_hat = self.gaussian_density_hat[:,3]
        
        elif fit_type == 'avg':
            if self.avg_grid is None:
                print('Avg grid has not been calculated yet. Cannot compare.')
                return
            else:
                fit_x_coord = self.avg_grid[:,:,:,1].reshape(-1)
                fit_y_coord = self.avg_grid[:,:,:,2].reshape(-1)
                fit_z_coord = self.avg_grid[:,:,:,3].reshape(-1)
                d_hat = self.avg_grid[:,:,:,0].reshape(-1)

        elif fit_type == 'max':
            if self.max_grid is None:
                print('Max grid has not been calculated yet. Cannot compare.')
                return
            else:
                fit_x_coord = self.max_grid[:,:,:,1].reshape(-1)
                fit_y_coord = self.max_grid[:,:,:,2].reshape(-1)
                fit_z_coord = self.max_grid[:,:,:,3].reshape(-1)
                d_hat = self.max_grid[:,:,:,0].reshape(-1)
        
        else:
            print ('Invalid fit type requested. Please choose one of: gaussian, avg, max', flush=True)
            return
                      
        true_x_coord = self.distribution[:,0]
        true_y_coord = self.distribution[:,1]
        true_z_coord = self.distribution[:,2]            
        true_d = self.distribution[:,3]
        
        if sparse == True:
            true_x_coord = self.distribution[:,0][::20]
            true_y_coord = self.distribution[:,1][::20]
            true_z_coord = self.distribution[:,2][::20]            
            true_d = self.distribution[:,3][::20]
            fit_x_coord = fit_x_coord[::20]
            fit_y_coord = fit_y_coord[::20]
            fit_z_coord = fit_z_coord[::20]
            d_hat = d_hat[::20]
        
        true_x_coord = pd.Series(true_x_coord)
        true_y_coord = pd.Series(true_y_coord)
        true_z_coord = pd.Series(true_z_coord)
        fit_x_coord = pd.Series(fit_x_coord)
        fit_y_coord = pd.Series(fit_y_coord)
        fit_z_coord = pd.Series(fit_z_coord)
        true_d = pd.Series(true_d)
        d_hat = pd.Series(d_hat)
        
        if vmin == None:
            vmin = min(true_d.min(), d_hat.min())
        else:
            true_d = true_d.loc[true_d > vmin]
            d_hat = d_hat.loc[d_hat>vmin]
        if vmax == None:
            vmax = max(true_d.max(), d_hat.max())
        else:
            true_d = true_d.loc[true_d<vmax]
            d_hat = d_hat.loc[d_hat<vmax]

        fig = plt.figure(figsize=(12, 6))
        ax1 = fig.add_subplot(1, 2, 1, projection='3d')  # 1 row, 2 columns, first subplot
        ax2 = fig.add_subplot(1, 2, 2, projection='3d')  # 1 row, 2 columns, second subplot
        
        sc1 = ax1.scatter(true_x_coord.iloc[true_d.index], true_y_coord.iloc[true_d.index], true_z_coord.iloc[true_d.index], c=true_d, cmap='viridis', s=5, vmin=vmin, vmax=vmax)
        sc2 = ax2.scatter(fit_x_coord.iloc[d_hat.index], fit_y_coord.iloc[d_hat.index], fit_z_coord.iloc[d_hat.index], c=d_hat, cmap='viridis', s=5, vmin=vmin, vmax=vmax)
        ax1.set_title('True Electron Density')
        ax2.set_title('Voxel Estimate')
        cbar1 = plt.colorbar(sc1, ax=ax1, fraction=0.046, pad=0.04)
        cbar1.set_label('True Electron Density')
        cbar2 = plt.colorbar(sc2, ax=ax2, fraction=0.046, pad=0.04)
        cbar2.set_label('Voxel Estimate')
        plt.show()


    def edensity_from_chargemol(self,filepath,grid_density=[10,10,10],cutoff=0.001):
        """
        Reads in an electron density distribution from .xyz files ChargeMol format 
        Format contains atomic coordinates, atomic partial charges+dipoles+quadrupoles, 
        and e-density distribution calculated using the equation e^(a-br) where a and 
        b are fit parameters are r is the radial distance from a given atom
        

        Parameters
        ----------
        filepath : str
            Path to the .xyz density file
        grid_density : list of float
            Number of points to use PER VOXEL along each dimension in creating the electron
            density distribution from the equation.
        cutoff : float
            Cutoff a.u. value for logging density value. Default is 0.001

        Returns
        -------
        None.

        """
        # Read in filelines
        with open(filepath,'r+') as f:
            filelines = f.readlines()
            
        # Parse to the e density section
        start = 0
        for i,line in enumerate(filelines):
            if 'The sperically averaged electron density of each atom fit to a function of the form exp(a - br)' in line:
                start = i+2
            elif start != 0 and line.strip():
                end = i-1
        edensity_info = filelines[start:end]
        
        # Get positions and eqn values of each atom in a table
        atom_eqn_info = np.zeros((len(edensity_info),5))
        for i,line in enumerate(edensity_info):
            atom_eqn_info[i,:] = [float(x) for x in line.split()[2:7]]
                
        # Create grid of points
        bounds = [[-self.box_lengths[0]/2,self.box_lengths[0]/2],
                  [-self.box_lengths[1]/2,self.box_lengths[1]/2],
                  [-self.box_lengths[2]/2,self.box_lengths[2]/2]] 
        x_span = [float(x) for x in np.linspace(bounds[0][0],bounds[0][1],grid_density[0]*self.grid_n[0])]
        y_span = [float(y) for y in np.linspace(bounds[1][0],bounds[1][1],grid_density[1]*self.grid_n[1])]
        z_span = [float(z) for z in np.linspace(bounds[2][0],bounds[2][1],grid_density[2]*self.grid_n[2])]
        distr_points = list(itertools.product(x_span,y_span,z_span))  
        distr_points.extend(atom_eqn_info[:,2:5])

        # Calculate the electron density at each point on the grid by summing
        # the contributions from each atom
        if start != 0:
            d_vals = np.zeros((len(distr_points)))
            for i,point in enumerate(distr_points):
                point_val = 0
                for j in range(len(atom_eqn_info)):
                    r = distance(point,atom_eqn_info[j,0:3])
                    a = atom_eqn_info[j,3]
                    b = atom_eqn_info[j,4]
                    point_val += np.exp(a-b*r)   
                d_vals[i] = point_val
            distr = np.hstack((distr_points,d_vals.reshape(len(d_vals),1)))
            self.distribution = distr[distr[:,3]>cutoff]
            
        else:
            print('This file does not appear to give the electron density distribution on the MOF')

    
    def edensity_from_numpy(self,filepath,cutoff=0.001):
        """
        Reads in an 3D electron from a .npy file assumed to have the data listed
        as x-coordinate, y-coordinate, z-coordinate, density value in a.u. with
        no other information in the file

        Parameters
        ----------
        filepath : str
            Path to the .npy density file
        cutoff : float
            Cutoff a.u. value for logging density value. Default is 0.001

        Returns
        -------
        None.
        
        """
        e_density = pd.DataFrame(np.load(filepath))
        e_density.columns = ['x','y','z','density']
        self.distribution = e_density.loc[e_density['density']>cutoff,:].to_numpy()
        self.center_edensity()
        # Calculate the required box_length to just encompass the full density profile
        max_length = np.round(np.max(np.abs(self.distribution[:,:3].reshape(-1))),0) *2 +1 
        self.set_box_lengths([max_length,max_length,max_length])


    def edensity_from_txt(self,filepath,cutoff=0.001):
        """
        Reads in an 3D electron from a .txt file assumed to have the data listed
        as x-coordinate, y-coordinate, z-coordinate, density value in a.u. with
        no other information in the file (Multiwfn txt output format)

        Parameters
        ----------
        filepath : str
            Path to the .txt density file
        cutoff : float
            Cutoff a.u. value for logging density value. Default is 0.001

        Returns
        -------
        None.
        
        """
        e_density = pd.read_table(filepath, sep='\s+', header=None)
        e_density.columns = ['x','y','z','density']
        self.distribution = e_density.loc[e_density['density']>cutoff,:].to_numpy()


    def edensity_to_avg_grid(self, cutoff=0.001):
        """
        Iterates over all the voxels in a volume. Calculates the average
        electron density in a voxel. Preprocessing step for convolutional 
        neural network training
        
        
        Parameters
        ----------
        cutoff : float
            Cutoff a.u. value for logging density value. Default is 0.001

        Returns
        -------
        avg_grid : np.array
            Voxel grid of shape (1, grid_n[0],grid_n[1],grid_n[2]). The first 
            dimension is the average electron density in a given voxel.
        """
        # Make sure the density is centered at [0,0,0]
        self.center_edensity()

        # Create placeholders
        self.avg_grid = np.zeros((4,self.grid_n[0],self.grid_n[1],self.grid_n[2]))
        multi_index = list(itertools.product(range(self.grid_n[0]),range(self.grid_n[1]),range(self.grid_n[2])))

        ### Find all non-zero density points within each grid voxel and fit to a 3D Gaussian
        distribution = pd.DataFrame(self.distribution, columns=['x','y','z','density'])
        # Calculate coordinate bounds of simulation box assuming an symmetrical
        # split on each axis
        bounds = [[-self.box_lengths[0]/2,self.box_lengths[0]/2],
                  [-self.box_lengths[1]/2,self.box_lengths[1]/2],
                  [-self.box_lengths[2]/2,self.box_lengths[2]/2]] 
        
        x0 = bounds[0][0]
        y0 = bounds[1][0]
        z0 = bounds[2][0]
        for index in range(len(multi_index)):            
            #Find the points in the distribution that are within a given voxel
            xi = multi_index[index][0]
            yi = multi_index[index][1]
            zi = multi_index[index][2]
            x1 = x0 + self.voxel_lengths[0]*xi
            x2 = x0 + self.voxel_lengths[0]*(xi+1)
            y1 = y0 + self.voxel_lengths[1]*yi
            y2 = y0 + self.voxel_lengths[1]*(yi+1)
            z1 = z0 + self.voxel_lengths[2]*zi
            z2 = z0 + self.voxel_lengths[2]*(zi+1)
            
            voxel_dist = distribution.loc[
                (distribution['x'] > x1) &
                (distribution['x'] < x2)]
            voxel_dist = voxel_dist.loc[
                (voxel_dist['y'] > y1) &
                (voxel_dist['y'] < y2)]
            voxel_dist = voxel_dist.loc[
                (voxel_dist['z'] > z1) &
                (voxel_dist['z'] < z2)]
            
            x_midpoint = np.mean([x1,x2])
            y_midpoint = np.mean([y1,y2])
            z_midpoint = np.mean([z1,z2])

            if len(voxel_dist)<1:
                self.avg_grid[:,xi,yi,zi] = np.array([0,x_midpoint,y_midpoint,z_midpoint])
          
            else:
                density = voxel_dist.loc[:,'density'].to_numpy()
                self.avg_grid[:,xi,yi,zi] = np.array([np.mean(density),x_midpoint,y_midpoint,z_midpoint])
        
        return self.avg_grid

        
    def edensity_to_gaussian_grid(self, cutoff=0.001):
        """
        Iterates over all the voxels in a volume. Fits a 3D Gaussian to the local
        electron density in the voxel. Preprocessing step for convolutional 
        neural network training
        
        
        Parameters
        ----------
        cutoff : float
            Cutoff a.u. value for logging density value when recreating the 
            distribution from the Gaussian fit. Default is 0.001

        Returns
        -------
        gaussian_grid : np.array
            Voxel grid of shape (7, grid_n[0],grid_n[1],grid_n[2]). The first
            dimension is the channels that will be fed into a 3d convolutional
            neural network. The 7 values are obtained from fitting a 3d Gaussian
            to the electron density distribution within voxel (grid_n[0][i],
            grid_n[1][j],grid_n[2][k]). The values are amplitude, x_mean, y_mean
            z_mean, x_sigma, y_sigma, z_sigma
        cov_grid : np.array
            (7,7 grid_n[0],grid_n[1],grid_n[2]) grid where the first two dimensions
            are the covariance matrix from the Gaussian fit of each voxel

        """
        
        # Make sure the density is centered at [0,0,0]
        self.center_edensity()
                
        # Create placeholders
        self.gaussian_grid = np.zeros((7,self.grid_n[0],self.grid_n[1],self.grid_n[2]))
        multi_index = list(itertools.product(range(self.grid_n[0]),range(self.grid_n[1]),range(self.grid_n[2])))
        self.cov_grid = np.zeros((3,3,self.grid_n[0],self.grid_n[1],self.grid_n[2]))
        grid_ks_test = np.zeros(self.grid_n)
        grid_p_val = np.zeros(self.grid_n)
        
        ### Find all non-zero density points within each grid voxel and fit to a 3D Gaussian
        distribution = pd.DataFrame(self.distribution, columns=['x','y','z','density'])
        # Calculate coordinate bounds of simulation box assuming an symmetrical
        # split on each axis
        bounds = [[-self.box_lengths[0]/2,self.box_lengths[0]/2],
                  [-self.box_lengths[1]/2,self.box_lengths[1]/2],
                  [-self.box_lengths[2]/2,self.box_lengths[2]/2]] 
        
        x0 = bounds[0][0]
        y0 = bounds[1][0]
        z0 = bounds[2][0]
        x_fits = []
        y_fits = []
        z_fits = []
        d_fits = []
        for index in range(len(multi_index)):
            #Find the points in the distribution that are within a given voxel
            xi = multi_index[index][0]
            yi = multi_index[index][1]
            zi = multi_index[index][2]
            x1 = x0 + self.voxel_lengths[0]*xi
            x2 = x0 + self.voxel_lengths[0]*(xi+1)
            y1 = y0 + self.voxel_lengths[1]*yi
            y2 = y0 + self.voxel_lengths[1]*(yi+1)
            z1 = z0 + self.voxel_lengths[2]*zi
            z2 = z0 + self.voxel_lengths[2]*(zi+1)
            
            voxel_dist = distribution.loc[
                (distribution['x'] > x1) &
                (distribution['x'] < x2)]
            voxel_dist = voxel_dist.loc[
                (voxel_dist['y'] > y1) &
                (voxel_dist['y'] < y2)]
            voxel_dist = voxel_dist.loc[
                (voxel_dist['z'] > z1) &
                (voxel_dist['z'] < z2)]
            
            
            # Use the Gaussian fit to recreate the density distribution for comparison
            # later
            # If the e density in a voxel is zero, enter a curve of zero amplitude
            # and 0 sigma along the x,y,z dimensions centered at the center 
            # of the voxel
            if len(voxel_dist)<1:
                x_midpoint = np.mean([x1,x2])
                y_midpoint = np.mean([y1,y2])
                z_midpoint = np.mean([z1,z2])
                self.gaussian_grid[:,xi,yi,zi] = np.array([0,x_midpoint,y_midpoint,z_midpoint,0,0,0])

            else:
                
                x_d = voxel_dist.loc[:,'x'].to_numpy().reshape(len(voxel_dist),1)
                y_d = voxel_dist.loc[:,'y'].to_numpy().reshape(len(voxel_dist),1)
                z_d = voxel_dist.loc[:,'z'].to_numpy().reshape(len(voxel_dist),1)
                
                distr_coords = np.hstack((x_d,y_d,z_d))
                density = voxel_dist.loc[:,'density'].to_numpy()
                amplitude = max(density)
                x_mu = x_d[np.argmax(density),0]
                y_mu = y_d[np.argmax(density),0]
                z_mu = z_d[np.argmax(density),0]
                
                # x_span = np.linspace(x1,x2,num=10)
                # y_span = np.linspace(y1,y2,num=10)
                # z_span = np.linspace(z1,z2,num=10)  
                x_span = np.linspace(x1,x2,num=10)
                x_span = np.concatenate((x_span,np.array([x_mu,x_mu-(x_span[1]-x_span[0])/4,x_mu+(x_span[1]-x_span[0])/4])))
                y_span = np.linspace(y1,y2,num=10)
                y_span = np.concatenate((y_span,np.array([y_mu,y_mu-(y_span[1]-y_span[0])/4,y_mu+(y_span[1]-y_span[0])/4])))
                z_span = np.linspace(z1,z2,num=10)
                z_span = np.concatenate((z_span,np.array([z_mu,z_mu-(z_span[1]-z_span[0])/4,z_mu+(z_span[1]-z_span[0])/4])))
                fit_coords = np.array(list(itertools.product(x_span,y_span,z_span)))
                
                x_fits += fit_coords[:,0].tolist()
                y_fits += fit_coords[:,1].tolist()
                z_fits += fit_coords[:,2].tolist()
                
                # x_fits += x_d[:,0].tolist()
                # y_fits += y_d[:,0].tolist()
                # z_fits += z_d[:,0].tolist()
                
                popt, pcov = stats.fit_gaussian_3d(distr_coords,amplitude,x_mu,y_mu,z_mu,density)
                self.gaussian_grid[0,xi,yi,zi] = amplitude
                self.gaussian_grid[1,xi,yi,zi] = x_mu
                self.gaussian_grid[2,xi,yi,zi] = y_mu
                self.gaussian_grid[3,xi,yi,zi] = z_mu
                self.gaussian_grid[4:,xi,yi,zi] = popt
                self.cov_grid[:,:,xi,yi,zi] = pcov
                
                # voxel_fit = stats.gaussian_3d(distr_coords, popt[0],popt[1],popt[2],amplitude,x_mu,y_mu,z_mu)
                voxel_fit = stats.gaussian_3d(fit_coords, popt[0],popt[1],popt[2],amplitude,x_mu,y_mu,z_mu)
                
                grid_ks_test[xi,yi,zi] = ks_2samp(density,voxel_fit).statistic
                grid_p_val[xi,yi,zi] = ks_2samp(density,voxel_fit).pvalue
                
                d_fits.extend(voxel_fit.tolist())

        self.gaussian_density_hat = pd.concat([pd.Series(x_fits),pd.Series(y_fits),pd.Series(z_fits),pd.Series(d_fits)],axis=1).to_numpy()
        self.gaussian_density_hat = self.gaussian_density_hat[self.gaussian_density_hat[:,3]>cutoff]
        
        return self.gaussian_grid, self.cov_grid, self.gaussian_density_hat, grid_ks_test, grid_p_val
    
    
    def edensity_to_max_grid(self, cutoff=0.001):
        """
        Iterates over all the voxels in a volume. Takes the max
        electron density value in a voxel. Preprocessing step for convolutional 
        neural network training
        
        
        Parameters
        ----------
        cutoff : float
            Cutoff a.u. value for logging density value. Default is 0.001

        Returns
        -------
        avg_grid : np.array
            Voxel grid of shape (1, grid_n[0],grid_n[1],grid_n[2]). The first 
            dimension is the average electron density in a given voxel.
        """
        # Make sure the density is centered at [0,0,0]
        self.center_edensity()

        # Create placeholders
        self.max_grid = np.zeros((self.grid_n[0],self.grid_n[1],self.grid_n[2],4))
        multi_index = list(itertools.product(range(self.grid_n[0]),range(self.grid_n[1]),range(self.grid_n[2])))

        ### Find all non-zero density points within each grid voxel and fit to a 3D Gaussian
        distribution = pd.DataFrame(self.distribution, columns=['x','y','z','density'])
        # Calculate coordinate bounds of simulation box assuming an symmetrical
        # split on each axis
        bounds = [[-self.box_lengths[0]/2,self.box_lengths[0]/2],
                  [-self.box_lengths[1]/2,self.box_lengths[1]/2],
                  [-self.box_lengths[2]/2,self.box_lengths[2]/2]] 
        
        x0 = bounds[0][0]
        y0 = bounds[1][0]
        z0 = bounds[2][0]
        for index in range(len(multi_index)):            
            #Find the points in the distribution that are within a given voxel
            xi = multi_index[index][0]
            yi = multi_index[index][1]
            zi = multi_index[index][2]
            x1 = x0 + self.voxel_lengths[0]*xi
            x2 = x0 + self.voxel_lengths[0]*(xi+1)
            y1 = y0 + self.voxel_lengths[1]*yi
            y2 = y0 + self.voxel_lengths[1]*(yi+1)
            z1 = z0 + self.voxel_lengths[2]*zi
            z2 = z0 + self.voxel_lengths[2]*(zi+1)
            
            voxel_dist = distribution.loc[
                (distribution['x'] > x1) &
                (distribution['x'] < x2)]
            voxel_dist = voxel_dist.loc[
                (voxel_dist['y'] > y1) &
                (voxel_dist['y'] < y2)]
            voxel_dist = voxel_dist.loc[
                (voxel_dist['z'] > z1) &
                (voxel_dist['z'] < z2)]
            
            x_midpoint = np.mean([x1,x2])
            y_midpoint = np.mean([y1,y2])
            z_midpoint = np.mean([z1,z2])

            if len(voxel_dist)<1:
                self.max_grid[xi,yi,zi,:] = np.array([x_midpoint,y_midpoint,z_midpoint,0])
          
            else:
                density = voxel_dist.loc[:,'density'].to_numpy()
                self.max_grid[xi,yi,zi,:] = np.array([x_midpoint,y_midpoint,z_midpoint,np.max(density)])
        
        return self.max_grid

    
    def estimate_boxlength_chargemol(self,filepath):
        """
        Estimates the required box length in an ChargeMol type xyz file 
        the highest absolute value of an atomic coordinate on any axis + 2x the 
        covalent radii of the atom type

        Parameters
        ----------
        filepath : str
            Path to the ChargeMol file

        Returns
        -------
        l : float
            Estimated required box length to just encompass the density distribution

        """
        
        # Read in filelines
        with open(filepath,'r+') as f:
            filelines = f.readlines()
            
        # Parse to the e density section
        start = 0
        for i,line in enumerate(filelines):
            if 'The sperically averaged electron density of each atom fit to a function of the form exp(a - br)' in line:
                start = i+2
            elif start != 0 and line.strip():
                end = i-1
        edensity_info = filelines[start:end]
        
        # Get types and positions of each atom in a table
        atom_info = pd.DataFrame()
        for i,line in enumerate(edensity_info):
            a_type = line.split()[1]
            coords = [float(x) for x in line.split()[2:5]]
            coords.insert(0,a_type)
            atom_info = pd.concat([atom_info, pd.DataFrame(coords).T],ignore_index=True)
        
        # Find the max absolute value of an atomic coordinate along any axis
        max_col = atom_info.iloc[:,1:].abs().max().idxmax()
        max_row = atom_info[max_col].abs().idxmax()
        max_length = atom_info.iloc[max_row,max_col]
        atom_type = atom_info.iloc[max_row,0]
        return max_length + cr[atom_type]*2
    

    def set_box_lengths(self,lengths):
        """
        Sets the self.box_lengths attribute and calculates voxel_lengths based on
        the number of voxels in the grid along each dimension

        Parameters
        ----------
        lengths : list of float
            The desired analysis space lengths along the x,y, and z axes in Angstroms

        Returns
        -------
        None.

        """
        self.box_lengths = lengths
        self.voxel_lengths = [self.box_lengths[i]/self.grid_n[i] for i in range(3)]
        
    
    def set_grid_n(self,n):
        """
        Sets the self.grid_n attribute and calculates voxel_lengths based on
        the number of voxels in the grid along each dimension

        Parameters
        ----------
        n : list of int
            Number of voxels along each dimension in the analysis space

        Returns
        -------
        None.

        """
        self.grid_n = n
        self.voxel_lengths = [self.box_lengths[i]/self.grid_n[i] for i in range(3)]
        
        
    def set_voxel_lengths(self,dimensions):
        """
        Sets the self.voxel_dim attribute and updates the number of voxels along
        each dimension based on the box lengths

        Parameters
        ----------
        dimensions : list of float
            The desired voxel dimensions along the x,y, and z axes in Angstroms

        Returns
        -------
        None.

        """
        self.voxel_lengths = dimensions
        self.grid_n = [int(np.round(self.box_lengths[i]/self.voxel_dim[i],0)) for i in range(3)]
        
        
        
        
        
        
        
        
        

