#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 13 14:12:38 2025

@author: mattrivera
"""

from typing import List, Optional
import numpy as np
from first_light.utils import atomic



class Atom:
    """
    Atom class. Base class for representing an element.

    Parameters
    ----------
        Sym : str, optional
            Symbol for Atom instantiation. Element symbol. Default is 'C'.
        xyz : list, optional
            List of coordinates for new atom. Default is [0.0, 0.0, 0.0].
        name : str, optional
            Unique identifier for Atom instantiation. Default is False.
    """

    def __init__(self,
                 Sym: str = 'C',
                 xyz: Optional[List[float]] = None,
                 name: Optional[str] = None,
                 occup=1.00,
                 ):

        # Element symbol
        self.sym = Sym
        if Sym not in list(atomic.MASS.keys()):  # Assign default values if not in dictionary.
            print(f"We didn't find {self.sym} in the dictionary. Assigning default of carbon!\n" )
            # Atomic mass
            self.mass = 12.0  # default atomic mass
            # Atomic number
            self.atno = 6  # default atomic number
            # Covalent radius
            self.rad = 0.75  # default atomic radius
        else:
            self.mass = atomic.MASS[Sym]
            self.atno = atomic.ATOMIC_NUMBER.index(Sym)
            self.rad = atomic.COVALENT_RADII[Sym]
        
        # Flag for atom name
        if name:
            self.name = name
        else:
            self.name = Sym
        
        # Coordinates
        if xyz is None:
            xyz = [0.0, 0.0, 0.0]
        self.xyz = [float(x) for x in xyz]      

    def mutate(self, newType='C'):
            """
            Mutate an element to another element in the Atom
    
            Parameters
            ----------
                newType : str, optional
                    Element name for new element. Default is 'C'.
            """
    
            if newType not in list(atomic.MASS.keys()):
                print(('Error, unknown atom atom type transformation to ' + str(newType)))
                print('no changes made')
            else:
                self.mass = atomic.MASS[newType]
                self.atno = atomic.ATOMIC_NUMBER.index[newType]
                self.rad = atomic.COVALENT_RADII[newType]
                self.name = newType
                self.sym = newType
    
    def translate(self, dxyz):
            """
            Move the Atom by a displacement vector.
    
            Parameters
            ----------
                dxyz : list
                    Displacement vector of length 3: [dx, dy, dz].
            """
            x, y, z = self.xyz
            self.xyz[0] = np.round(x + dxyz[0],6)
            self.xyz[1] = np.round(y + dxyz[1],6)
            self.xyz[2] = np.round(z + dxyz[2],6)