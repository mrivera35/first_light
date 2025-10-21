#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 13 10:44:56 2025

@author: mattrivera
"""

from typing import List, Optional
import numpy as np
import pandas as pd
import os
from scipy.spatial.distance import cdist
import copy

from pymatgen.core.structure import Structure as pmgs
from pymatgen.core.structure import Lattice
from pymatgen.symmetry.groups import SpaceGroup
from pymatgen.core.operations import SymmOp
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from first_light.utils import file_utils as fu
from first_light.utils import geometry
from first_light.classes.Atom import Atom
from first_light.utils.atomic import MASS,COVALENT_RADII, METALS_SYM



file_dir = os.path.dirname(os.path.realpath(__file__))



class Structure:
    """
    Holds information about a molecular system, used to do manipulations.
    Reads information from structure file (XYZ or CIF) or is directly
    built in first_light. Please be cautious with periodic systems.
    
    Example instantiation from an CIF file:
    
    >>> complex_mol = Structure()
    >>> complex_mol.readfromcif('MOF.cif')  
    
    """
    
    def __init__(self, name='ABC'):
        # List of Atom objects
        self.atoms: List[Atom] = []
        # Number of atoms
        self.natoms = 0
        # Mass of molecule
        self.mass = 0
        # Name of molecule 
        self.name = name
        # Holder for molecular graph
        self.graph = pd.DataFrame()
        # Holder for metals
        self.metals: Optional[List[str]] = None
        # Holder for cell parameters if used
        self.cell_lengths: Optional[List[float]] = None
        self.cell_angles: Optional[List[float]] = None
        self.cell_vectors: Optional[List[List[float]]] = None
        # Holder for the center of mass
        self.com: Optional[List[float]] = None
        # Holder for space group
        self.space_group = None
        # Holder for symmetry ops list
        self.symops: Optional[List[float]] = None
        # Holder for atom_table
        self.atom_table = None
        # Holder for a pymatgen Structure
        self.pmgs = None
        # Holder for the units of the coordinates to help keep track
        coord_units = 'fractional'
        # General dict for any other information that may be useful
        self.other = {}

    def add_atom(self, atom):
        """
        Adds an Atom object to the Structure

        Parameters
        ----------
        atom : first_light.classes.Atom
            Package Atom object

        Returns
        -------
        None.

        """
        self.atoms.append(atom)
        self.natoms+=1
        self.mass+=atom.mass
        self.graph = pd.concat([self.graph,pd.DataFrame(np.zeros((1,len(self.atoms))),index=[atom.name], columns=[x.name for x in self.atoms])])
        self.graph = pd.concat([self.graph,pd.DataFrame(np.zeros((len(self.atoms),1)),[x.name for x in self.atoms],columns=[atom.name])])

    
    def add_atoms(self, atoms):
        """
        Adds a list of atoms to the Structure. Make sure the new atoms do not have
        labels that conflict with existing atoms

        Parameters
        ----------
        atoms : list of classes.Atom
            Atoms to be added to the structure

        Returns
        -------
        None.

        """
        
        self.atoms.extend(atoms)
        self.natoms += len(atoms)
        self.mass += np.sum([x.mass for x in atoms])
        row_addition = pd.DataFrame(np.zeros((len(atoms),len(self.atoms))),
                                                        index=[atom.name for atom in atoms], columns=[x.name for x in self.atoms])
        col_addition = pd.DataFrame(np.zeros((len(self.atoms),len(atoms))),
                                                        index=[x.name for x in self.atoms], columns=[atom.name for atom in atoms])
        self.graph = pd.concat([self.graph,row_addition])
        self.graph.iloc[:,-len(atoms):] = col_addition


    def add_bond(self,atom1,atom2):
        """
        Adds a bond between two atoms by updating the adjacency matrix

        Parameters
        ----------
        atom1 : str
            Atom.name of the first atom
        atom2 : str
            Atom.name of the second atom

        Returns
        -------
        None.

        """
        if atom1 not in list(self.graph.index):
            print(f"{atom1} not found in molecular graph! Please check label")
        elif atom1 not in list(self.graph.index):
            print(f"{atom2} not found in molecular graph! Please check label")
        else:
            self.graph.loc[atom1,atom2] = 1
            self.graph.loc[atom2,atom1] = 1
     
        
    def add_substructure(self, substructure, method = 'bonded', main_connecting_atom=None, 
                         substructure_connecting_atom=None, bonding_vector=None, coords=None,
                         sterics_check = True):
        """
        Adds a substructure to the Structure object. Either bonded or 
        free must be specified by the 'method' argument. The function will check for steric
        issues on placement but will not optimize sterics. If a steric issue is encountered that
        can't be resolved the function will throw an error. Note that all coordinates
        in both the substructure and coords are assumed to be in Angstrom, but the main
        structure is assumed to be fractional.

        Parameters
        ----------
        substructure : classes.Structure
            A Structure object to add to the main Structure object
        method : str
            How to add the substructure to the main Structure. The options are:
                - bonded: Bond the substructure to an available atom on the main
                          structure. The substructure will be placed so that the
                          vector between the main structure atom and the substructure
                          bonding atom bisects the bond vectors between whatever
                          atoms the main structure atom may be bonded to but in the
                          opposite direction. Alternatively,
                          a bond vector may be specified. The bond length will 
                          be estimated as sum of the two atoms covalent
                          radii. The labels of the connecting atoms must be specified
                - free: Place the substructure unbound to the main structure with its
                        center of mass placed at coords
            The default is bonded
        main_connecting_atom : str, optional
            If the substructure is bonding to the main structure, provide the label 
            of the main structure atom that is bonding. Must be provided if method='bonded'
        substructure_connecting_atom : str, optional
            If the substructure is bonding to the main structure, provide the label 
            of the substructure atom that is bonding. Must be provided if method='bonded'
        bonding_vector : numpy array, optional
            Optional bonding vector along which to align the substructure at the attachment
            point. If none is provided, an estimate will be calculated based on the 
            bonding vectors of the main_connecting_atom to all of the atoms it is
            bonded to
        coords : np.array, optional
            3D coordinates of where to place the center of mass of the substructure
            within the main Structure. This must be provided if method='free'
        sterics_check : bool
            Whether to run a sterics check on the new structure. If it fails the original
            object will be returned with a print statement indicating failure. If no
            sterics check is performed, the substituted structure will be returned 
            regardles. Default is True.
        Returns
        -------
        None.

        """
        # Make copies of the objects to work from
        substructure = copy.deepcopy(substructure)
        main_structure = copy.deepcopy(self)
        main_structure.center_on_unit_cell()
        # Convert all coordinates in the main Structure to Cartesian
        for atom in main_structure.atoms:
            atom.xyz = np.matmul(atom.xyz, main_structure.cell_vectors)
        
        
        if method == 'bonded':
            if main_connecting_atom == None:
                print('No connection point indicated! Please provide the label of the connecting atom to attach the substructure to')
                return
            elif substructure_connecting_atom == None:
                print('No connection point indicated! Please provide the label of the connecting atom on the substructure')
                return
            else:
                # Translate the main Structure so the connection point is at the origin
                for atom in main_structure.atoms:
                    if atom.name == main_connecting_atom:
                        main_atom = atom
                main_structure.translate_all(-1*np.array(main_atom.xyz))
                rotation_point = main_atom.xyz
                
                # Translate the substructure so the connection point is at the origin
                for atom in substructure.atoms:
                    if atom.name == substructure_connecting_atom:
                        substr_atom = atom
                substructure.translate_all(-1*np.array(substr_atom.xyz))
                
                # Create a bonding vector on the substructure by finding the vector
                # that bisects all the bonds the connecting atom is making
                substr_bonded_atoms = substructure.get_bonded_atoms(substructure_connecting_atom)
                substr_bond_vectors = []
                for atom in substructure.atoms:
                    if atom.name in substr_bonded_atoms:
                        substr_bond_vectors.append(np.array(atom.xyz)-np.array(substr_atom.xyz))
                substr_bisector = geometry.vector_bisector(substr_bond_vectors)
                                
                # If no bonding vector on the main Structure is provided, find the 
                # bisector of the other bonds it is making. Else use the bonding vector
                if any(bonding_vector) == None:
                    main_bonded_atoms = main_structure.get_bonded_atoms(main_connecting_atom)
                    main_bond_vectors = []
                    for atom in main_structure.atoms:
                        if atom.name in main_bonded_atoms:
                            main_bond_vectors.append(np.array(atom.xyz)-np.array(main_atom.xyz))
                    main_bisector = geometry.vector_bisector(main_bond_vectors)
                    # Get the approximate bond length
                    bond_length = main_atom.rad + substr_atom.rad
                else:
                    main_bisector = bonding_vector
                    bond_length = np.linalg.norm(bonding_vector)
        
                # Align the substructure bisector to the main Structure bisector
                # to align the substructure molecule to the main Structure bisector
                rot_mat = np.cross(main_bisector, substr_bisector)
                u = rot_mat/np.linalg.norm(rot_mat)
                theta = geometry.vecangle(main_bisector, substr_bisector) * np.pi/180
                
                # Iterate over all the substructure atoms to align the bonding vectors
                for atom in substructure.atoms:
                    atom.xyz = geometry.PointRotateAxis(u, [0,0,0], atom.xyz , theta)
        
                # Rotate the atoms in the substructure so its atoms point away from
                # the main Structure and move them along the main bisector vector 
                # to the correct distance
                rot_mat = geometry.align_vectors(substr_bisector, main_bisector)
                for atom in substructure.atoms:
                    atom.xyz = geometry.PointRotateMat(atom.xyz, rot_mat)
                    atom.xyz = geometry.move_point(atom.xyz, main_bisector, bond_length)
                
                # Have to update the names of the substructure atoms so they all
                # have unique labels when added to the main structure
                atom_types = {}
                for atom in main_structure.atoms:
                    if atom.sym not in list(atom_types.keys()):
                        atom_types[atom.sym] = 1
                    else:
                        atom_types[atom.sym] += 1
                for atom in substructure.atoms:
                    if atom.sym not in list(atom_types.keys()):
                        atom_types[atom.sym] = 1
                    else:
                        atom_types[atom.sym] += 1
                    new_name = atom.sym + str(atom_types[atom.sym]) + 'S'
                    if atom.name == substructure_connecting_atom:
                        new_substr_connecting_name = new_name
                    atom.name = new_name
                substructure.make_graph(fractional=False)

                # Formally add the substructure atoms to the main Structure
                main_structure.add_atoms(substructure.atoms)
                
                # Add the new bonds to the main structure adjacency matrix
                main_structure.add_bond(main_atom.name, new_substr_connecting_name)
                for atom in substructure.atoms:
                    bonds = substructure.get_bonded_atoms(atom.name)
                    for b in bonds:
                        main_structure.add_bond(atom.name,b)
                

        elif method == 'free':
            if any(coords) == None:
                print('No coordinates provided for where to place the unbound guest molecule! Please provide coordinates.')
                return
            else:
                # Translate the substructure so the center of mass is at coords
                substructure.center_structure()
                substructure.translate_all(np.array(coords))

                # Have to update the names of the substructure atoms so they all
                # have unique labels when added to the main structure
                atom_types = {}
                for atom in main_structure.atoms:
                    if atom.sym not in list(atom_types.keys()):
                        atom_types[atom.sym] = 1
                    else:
                        atom_types[atom.sym] += 1
                for atom in substructure.atoms:
                    if atom.sym not in list(atom_types.keys()):
                        atom_types[atom.sym] = 1
                    else:
                        atom_types[atom.sym] += 1
                    atom.name = atom.sym + str(atom_types[atom.sym]) +'S'
                substructure.make_graph(fractional=False)
                
                # Formally add the substructure atoms to the main Structure
                main_structure.add_atoms(substructure.atoms)
                
                # Add the new bonds to the main structure adjacency matrix
                for atom in substructure.atoms:
                    bonds = substructure.get_bonded_atoms(atom.name)
                    for b in bonds:
                        main_structure.add_bond(atom.name,b)
                
                # Set a main_bisector and main_atom for the overlap check
                # Find the primary axis as the vector between the two farthest
                # atoms and create an orthogonal vector to rotate about
                farthest_atoms = substructure.find_longest_dist()
                f_atoms = []
                for atom in substructure.atoms:
                    if atom.name in farthest_atoms[:2]:
                        f_atoms.append(atom)
                main_axis = np.array(f_atoms[1].xyz) - np.array(f_atoms[0].xyz)
                main_bisector = np.array([main_axis[1]+main_axis[2],main_axis[2]-main_axis[0],-main_axis[0]-main_axis[1]])
                rotation_point = main_structure.com
                
        if sterics_check == True:
            # Do a sterics check before accepting changes
            if main_structure.overlap_check()[0] == False:
                # Convert the coordinates back to fractional and center the structure
                # at its center of mass
                main_structure.center_structure()
                for atom in main_structure.atoms:
                    atom.xyz = fu.cartesian_to_fractional(atom.xyz, main_structure.cell_vectors)     
                self.__dict__.update(main_structure.__dict__)
                success = True
            else:
                # If there is overlap, try rotating the substructure by 15 degrees
                # about it's bond to the main structure until making a full revolution
                
                # Make a list of the substructure Atoms that were duplicated in the main_structure object
                substr_labels = [x.name for x in substructure.atoms]
                substr_atoms = []
                for atom in self.atoms:
                    if atom.name in substr_labels:
                        substr_atoms.append(atom)
                
                # Try rotating by 15 degrees until there is no longer overlap. If
                # a full revolution is made and there is still overlap, the substructure
                # will not be added
                for d in range(0,360,15):
                    main_structure.rotate_substructure(substr_atoms, main_bisector, rotation_point, d)
                    if main_structure.overlap_check(cutoff=1.3)[0] == False:
                        # Convert the coordinates back to fractional and center the structure
                        # at its center of mass
                        main_structure.center_structure()
                        for atom in main_structure.atoms:
                            atom.xyz = fu.cartesian_to_fractional(atom.xyz, main_structure.cell_vectors)     
                        self.__dict__.update(main_structure.__dict__)
                        success = True
                        break
                    else:
                        continue
                if d == 345:
                    print('Unable to add substructure due to steric overlap. Try another atomic position')                        
                    success = False
          
        else:
            # Convert the coordinates back to fractional and center the structure
            # at its center of mass
            main_structure.center_structure()
            for atom in main_structure.atoms:
                atom.xyz = fu.cartesian_to_fractional(atom.xyz, main_structure.cell_vectors)     
            self.__dict__.update(main_structure.__dict__)
            success = True
    
        return success
    
    
    def rotate_substructure(self, substructure, rotation_axis, point, degree):
        """
        Rotates part of a molecule degree degrees about rotation_axis

        Parameters
        ----------
        substructure : list of classes.Atom
            The Atom objects to rotate. Note that these should still reference back
            to Atoms in the full Structure and not a separate substructure object.
        rotation_axis : np.array
            Axis of rotation of the substructure
        point : np.array
            Reference point along axis
        degree : float
            How many degrees to rotate about axis
        Returns
        -------
        None.

        """        
        for atom in substructure:
            atom.xyz = geometry.PointRotateAxis(rotation_axis, point, atom.xyz, degree*np.pi/180)
    
    
    def overlap_check(self, cutoff=1.5):
        """
        Helper function to check for atomic overlap. Primarily for use when adding
        a substructure to a Structure object. Coordinates are assumed to already be 
        Cartesian
        
        Parameters
        ----------
        cutoff : float
            Multiplier of the minimum atomic radius that is allowable for determining
            overlap. Default is 1.5
        Returns
        -------
        overlap : bool
            Whether or not there is any atomic overlap
        overlapping_atoms : list of str
            List of the atoms that are overlapping
        """
        # Make a matrix of pairwise distances
        coords = np.array([a.xyz for a in self.atoms])
        labels = [a.name for a in self.atoms]
        distances = cdist(coords, coords)
        distances = pd.DataFrame(distances, index=labels, columns=labels)
        # Make a matrix of minimum allowable distances
        radii = np.array([x.rad for x in self.atoms])
        min_distances = pd.DataFrame(np.minimum(radii[:, None], radii[None, :])*cutoff,index=labels, columns=labels)
        
        # Find instances where the interatomic distance is less than the minimum
        diffs = distances.subtract(min_distances)
        mask = (diffs < 0) & (~np.eye(len(diffs), dtype=bool))
        overlapping_atoms = mask.stack()[lambda x: x].index
        
        if len(overlapping_atoms) == 0:
            overlap = False
            return overlap, 
        else:
            overlap = True
            unique = []
            seen = set()         
            for lst in overlapping_atoms.tolist():
                key = tuple(sorted(lst))  # use sorted tuple as a permutation-invariant key
                if key not in seen:
                    seen.add(key)
                    unique.append(lst)
            return overlap, unique
    

    
    def calc_center_of_mass(self):
        """
        Calculate the center of mass of the Structure and assign to the 
        "com" attribute

        Returns
        -------
        None.

        """
        atom_masses = [a.mass for a in self.atoms]
        atom_coords = [a.xyz for a in self.atoms]
        center = geometry.center_of_mass(atom_masses, atom_coords)
        self.com = center
    
    
    def center_structure(self):
        """
        Translates all the atoms in the structure so that the center of mass
        is at coordinates (0,0,0)

        Returns
        -------
        None.

        """
        self.translate_all([-1*c for c in self.com])
        self.calc_center_of_mass()
    
    
    def center_on_unit_cell(self):
        """
        Translates all atoms in the structure so the center of mass is at the center of
        the crystal's unit cell. Assumes coordinates are fractional and the origin 
        is currently the structure center of mass

        Returns
        -------
        None.

        """
        self.center_structure()
        self.translate_all([(0.5-self.com[i]) for i in range(3)])
        self.calc_center_of_mass()
        
        
    
    def del_atom(self, atom):
        """
        Removes atom from Structure object

        Parameters
        ----------
        atom : str
            Label of the atom to remove

        Returns
        -------
        None.

        """
        labels = [n.name for n in self.atoms]
        
        if atom in labels:
            for i,a_i in enumerate(labels):
                if a_i == atom:        
                    self.mass = self.mass - self.atoms[i].mass
                    self.atoms.pop(i)
                    break
            
            self.natoms = self.natoms-1
            self.graph = self.graph.drop(atom,inplace=False)
            self.graph = self.graph.drop(atom,axis=1,inplace=False)
            self.calc_center_of_mass()
        else:
            print(f"Atom {atom} not found! Please check the input label")
    
        
        
    def del_atoms(self, labels, update_labels=True):
        """
        Removes list of atoms from Structure object

        Parameters
        ----------
        labels : list of str
            Labels of the atoms to remove
        update_labels : bool
            Whether to renumber the atoms to update the atom labels. Default 
            is True

        Returns
        -------
        None.

        """
        current_labels = [n.name for n in self.atoms]
        
        i_to_remove = []
        for i,l in enumerate(current_labels):
            if l in labels:
                i_to_remove.append(i)
                self.mass = self.mass - self.atoms[i].mass        
        i_to_remove.sort(reverse=True)
        
        for i in i_to_remove:
            self.atoms.pop(i)
        
        self.natoms = self.natoms-len(labels)
        self.graph = self.graph.drop(labels,axis=0,inplace=False)
        self.graph = self.graph.drop(labels,axis=1,inplace=False)
        self.calc_center_of_mass()
        if update_labels == True:
            self.update_labels()
        
        
    def del_bond(self, atom1, atom2):
        """
        Removes a bond from object adjacency matrix

        Parameters
        ----------
        atom1 : str
            Label of the first atom in the bond
        atom2 : str
            Label of the second atom in the bond

        Returns
        -------
        None.

        """
        
        if atom1 not in list(self.graph.index):
            print(f"{atom1} not found in molecular graph! Please check label")
        elif atom1 not in list(self.graph.index):
            print(f"{atom2} not found in molecular graph! Please check label")
        elif self.graph.loc[atom1,atom2] != 1:
            print(f"No bond currently exists between {atom1} and atom{2}!")
        else:
            self.graph.loc[atom1,atom2] = 0
            self.graph.loc[atom2,atom1] = 0
    
    def delete_free_atoms(self):
        """
        Removes individual atoms that are not bound to anything else

        Returns
        -------
        None.

        """
        components_dict = fu.identify_connected_components(self.graph)
        to_delete = []
        for fragment in list(components_dict.keys()):
            if components_dict[fragment][0] == 1:
                to_delete.append(components_dict[fragment][1][0])
        self.del_atoms(to_delete)


    def find_interatomic_dist(self, atom1, atom2):
        """
        Finds the distance between two atoms in the Structure. Returns the 
        distance

        Parameters
        ----------
        atom1 : str
            Label of atom 1
        atom2 : str
            Label of atom 2

        Returns
        -------
        dist : float
            The distance between the two atoms

        """
        labels = [a.name for a in self.atoms]
        if atom1 not in labels:
            print(f"{atom1} not found! Please check label")
        if atom2 not in labels:
            print(f"{atom2} not found! Please check label")
        else:
            atom1 = self.atoms[labels.index(atom1)]
            atom2 = self.atoms[labels.index(atom2)]
            dist = geometry.distance(atom1.xyz, atom2.xyz)
        return dist
    

    def find_longest_dist(self):
        """
        Finds the longest distance between two atoms in the Structure. Returns
        the atom labels and the distance

        Returns
        -------
        atom1 : str
            Label of atom 1
        atom2 : str
            Label of atom 2
        dist : float
            The distance between the two atoms

        """
        positions = [a.xyz for a in self.atoms]
        pairwise_dist = cdist(positions,positions)
        atom_indeces = np.unravel_index(np.argmax(pairwise_dist),(len(self.atoms),len(self.atoms)))
        atom1_label = self.atoms[atom_indeces[0]].name
        atom2_label = self.atoms[atom_indeces[1]].name
        max_dist = float(np.max(pairwise_dist))
        return atom1_label, atom2_label, max_dist
 
    
    def find_substructures(self,substructure_type='mof_linker_body', substructures=None):
        """
        Finds the atoms of the specified substructures in the molecule

        Parameters
        ----------
        substructure_type : str
            Which type of substructure to search for. Default is 'mof_linker_body'. Other options are
            'mof_linker_functional_group', 'solvent' and 'gas'
        substructures : list
            List of the names of the substructures. Default is None. If None,
            will find all substructures in the mof_linker_body and 
            mof_linker_functional_group libraries

        Returns
        -------
        s_dict : dict
            Dict of the identified substructures

        """
        # Create atom_table and cell_vectors
        atom_table = self.make_atom_table()
        cell_vectors = fu.calc_cell_vectors(self.cell_lengths, self.cell_angles)
        # Find the substructures
        s_dict = fu.find_substructures(atom_table, cell_vectors, to_find=substructures)       
        return s_dict
    
    
    def get_atom(self,label):
        """
        Find the Atom object associated with a label

        Parameters
        ----------
        label : str
            Name of the Atom object to find

        Returns
        -------
        atom : classes.Atom object

        """
        for a in self.atoms:
            if a.name == label:
                return a    
    
    
    def get_bonded_atoms(self,atom_label):
        """
        Uses the adjacency matrix to return a list of all atoms that are bonded
        to a given atom, indicated by its label

        Parameters
        ----------
        atom_label : str
            Atom to find bonded atoms of

        Returns
        -------
        bonded_atoms : list
            List of the labels of atoms bonded to atom_label

        """
        bonded_atoms = self.graph.loc[:,atom_label].loc[self.graph[atom_label]==1].index.tolist()
        return bonded_atoms
        
    
    def make_atom_table(self):
        """
        Creates an atom table from the structure. Primarily used to facilitate
        using functions in utils/file_utils

        Returns
        -------
        atom_table : pandas DataFrame
            Table with all of the information that is available about the atoms in the CIF. 
            Shape is N_atoms x N_parameters-1 given in CIF 

        """
        atom_table = pd.DataFrame()
        index = []
        for atom in self.atoms:
            index.append(atom.name)
            atom_info = pd.DataFrame([atom.sym,float(atom.xyz[0]),float(atom.xyz[1]),float(atom.xyz[2])]).T
            atom_table = pd.concat([atom_table,atom_info],ignore_index=True)
        atom_table.index = index
        atom_table.columns = ['_atom_site_type_symbol','_atom_site_fract_x','_atom_site_fract_y','_atom_site_fract_z']
        self.atom_table = atom_table
        return atom_table
    
    
    def make_graph(self,fractional=True):
        """
        Creates an adjacency matrix for the molecule if one does not already
        exists
        
        Parameters
        ----------
        fractional : bool
            Whether the coordinates are fractional or not. Default is True

        Returns
        -------
        None.

        """
        atom_table = self.make_atom_table()
        if fractional==False:
            atom_table.columns = ['_atom_site_type_symbol','_cartesian_x','_cartesian_y','_cartesian_z']
        cell_vectors = fu.calc_cell_vectors(self.cell_lengths, self.cell_angles)
        self.graph = fu.adjacency_matrix_from_atom_table(atom_table, cell_vectors=cell_vectors,fractional=fractional)
        
    
    def make_pymatgen(self,space_group=None, symops = ['x, y, z']):
        """
        Creates a pymatgen Structure object to make using built-in methods
        and operations easier. Coords are assumed to be fractional. Must provide
        either space_group or symop
        
        Parameters
        ----------
        space_group : str
            Space group of the structure. Default is P1
        symop : list of str
            List of relevant symmetry operations. Default is ['x, y, z']

        Returns
        -------
        pmg_structure : pymatgen Structure object
            Returns a separate pymatgen object and also saves to an fl Structure
            attribute

        """
        # Build lattice
        atom_table = self.make_atom_table()
        lattice = Lattice.from_parameters(self.cell_lengths[0], 
                                            self.cell_lengths[1], 
                                            self.cell_lengths[2],
                                            self.cell_angles[0],
                                            self.cell_angles[1],
                                            self.cell_angles[2])
        # Define symmetry operations
        if space_group == None:
            symm_ops = [SymmOp.from_xyz_str(xyz_str) for xyz_str in symops]
        else:
            sg = SpaceGroup(space_group)
            symm_ops = sg.symmetry_ops
        
        # Create atoms from symmetry and lattice parameters
        species = atom_table.loc[:,'_atom_site_type_symbol'].tolist()
        coords = atom_table.loc[:,['_atom_site_fract_x','_atom_site_fract_y','_atom_site_fract_z']].to_numpy()       
        all_species = []
        all_coords = []
        for sp, fc in zip(species, coords):
            for op in symm_ops:
                new_coord = op.operate(fc) % 1.0  # wrap into unit cell
                all_species.append(sp)
                all_coords.append(new_coord)
        pmg_structure = pmgs(lattice = lattice,
                             species = all_species,
                             coords = all_coords,
                            )        
        self.pmgs = pmg_structure
        
        return pmg_structure
        
            
    def readfromcif(self, filepath):
        """
        Read a CIF into a Structure object using cif_utils.readcif()

        Parameters
        ----------
        filepath : str
            Filepath to the desired CIF

        Returns
        -------
        None.

        """
        # cif_utils.readcif() output
        file_output = fu.readcif(filepath)
        self.cell_lengths = file_output[1]
        self.cell_angles = file_output[2]
        self.cell_vectors = fu.calc_cell_vectors(self.cell_lengths, self.cell_angles)
        self.graph = file_output[4]
        self.space_group = file_output[5]
        self.symops = file_output[6]
        self.natoms = 0
        self.mass = 0
        self.name = os.path.basename(filepath).replace('.cif','')
        
        # Add atoms to the Structure
        atoms = file_output[3]
        for a_i in range(len(atoms)):
            self.natoms+=1
            label = atoms.index[a_i]
            symbol = atoms.loc[label,'_atom_site_type_symbol']
            x = atoms.loc[label,'_atom_site_fract_x']
            y = atoms.loc[label,'_atom_site_fract_y']
            z = atoms.loc[label,'_atom_site_fract_z']
            new_atom = Atom(Sym=symbol, name=label, xyz=[x,y,z])
            self.atoms.append(new_atom)
            self.mass+=new_atom.mass
        
        # Calculate the center of mass
        self.calc_center_of_mass()
        
        # Add any other information to the 'other' attribute
        for c in list(atoms.columns):
            if c not in ['_atom_site_type_symbol','_atom_site_fract_x','_atom_site_fract_y','_atom_site_fract_z']:
                self.other[c] = atoms.loc[:,c]        
    
    
    def readfromxyz(self,filepath):
        """
        Reads in and creates a Structure object from an xyz file

        Parameters
        ----------
        filepath : str
            Filepath to read in 

        Returns
        -------
        struct : classes.Structure
            New Structure class

        """
        # Read in the xyz file and make an dict of atom types and coordinates
        new_atoms = fu.read_substructure_xyz(filepath,read_H=True)
        atom_type_numbers = {}
        self.mass = 0
        for atom in list(new_atoms.keys()):
            if new_atoms[atom][0] not in list(atom_type_numbers.keys()):
                atom_type_numbers[new_atoms[atom][0]] = 1
            else:
                atom_type_numbers[new_atoms[atom][0]]+=1
            self.atoms.append(Atom(Sym=new_atoms[atom][0],
                                   xyz=new_atoms[atom][1],
                                   name=new_atoms[atom][0]+str(atom_type_numbers[new_atoms[atom][0]])))
        
            self.mass += MASS[new_atoms[atom][0]]
            
        # Assume a P1 symmetry and make the cell lengths the longest interatomic distance + 2 angstroms
        self.cell_angles =[90,90,90]
        cell_length = self.find_longest_dist()[2] + 2
        self.cell_lengths = [cell_length,cell_length,cell_length]
        self.make_graph(fractional=False)
        self.calc_center_of_mass()
        self.center_on_unit_cell()
        

    def standardize_position_and_orientation(self):
        """
        Standardizes the 3D position and orientation of the Structure.
        Translates all the atoms so that the center of mass is at the center of its unit cell.
        Rotates the structure to align the farthest atom from the center of 
        mass to the positive x-axis. Then rotates the structure so that the 
        line between the atom farthest from the x-axis is aligned to the 
        positive y-axis.

        Returns
        -------
        None.

        """
        #Center the structure
        self.center_on_unit_cell()
        
        #Find the most distant atom
        max_dist = 0
        for atom in self.atoms:
            dist = geometry.distance(atom.xyz, (0,0,0))
            if dist > max_dist:
                max_dist = dist
                a1 = atom
        
        # Find the rotation angle and vector to align farthest atom with
        # positive x-axis
        fa_direction = a1.xyz/np.linalg.norm(a1.xyz)
        rot_mat = np.cross(fa_direction, [1,0,0])
        u = rot_mat/np.linalg.norm(rot_mat)
        theta = geometry.vecangle(fa_direction,[1,0,0]) * np.pi/180
        # Iterate over all the atoms to rotate the structure
        for atom in self.atoms:
            atom.xyz = geometry.PointRotateAxis(u, [0,0,0], atom.xyz , theta)
        
        # Find the atom farthest from the x-axis in the new orientation
        max_dist = 0
        for atom in self.atoms:
            d_from_x = geometry.point_line_distance(atom.xyz, [-1,0,0], [1,0,0])
            if d_from_x > max_dist:
                max_dist = d_from_x
                a2 = atom
        
        # Rotate the structure about the x-axis to align the orthogonal 
        # vector from the x-axis to a2 to the positive y-axis
        theta = geometry.vecangle(a2.xyz, [a2.xyz[0],1,0]) * np.pi/180
        for atom in self.atoms:
            atom.xyz = geometry.PointRotateAxis([1,0,0], [0,0,0], atom.xyz, theta)

    
    def substructure_from_atom_labels(self,labels):
        """
        Creates a Structure object that is a substructure of the main Structure 
        from the atom labels

        Parameters
        ----------
        labels : list
            Labels of atoms in the main structure to add to substructure

        Returns
        -------
        substructure : classes.Structure object

        """
        substructure = Structure()
        for atom in self.atoms:
            if atom.name in labels:
                substructure.add_atom(atom)
        substructure.cell_angles = self.cell_angles
        substructure.cell_lengths = self.cell_lengths
        substructure.cell_vectors = self.cell_vectors
        
        return substructure
        
    
    def translate_all(self, dxyz):
        """
        Move the position of all atoms in the Structure by a given 
        displacement vector

        Parameters
        ----------
        dxyz : list of float
            Displacement vector

        Returns
        -------
        None.

        """
        for atom in self.atoms:
            atom.translate(dxyz)
    
        
    def update_labels(self):
        """
        Updates the labels of atoms after changes to keep the naming consistent

        Returns
        -------
        None.

        """
        atom_types = {}
        for atom in self.atoms:
            if atom.sym not in (list(atom_types.keys())):
                atom_types[atom.sym] = 1
            else:
                atom_types[atom.sym] += 1
            atom.name = atom.sym + str(atom_types[atom.sym])
        atom_table = self.make_atom_table()
        self.graph.index = atom_table.index
        self.graph.columns = atom_table.index

        
    def writetocif(self,filepath,p1=False):
        """
        Writes a CIF with from the provided information. Will save with P1 symmetry
    
        Parameters
        ----------
        filepath : str
            Path to where you want the CIF to be saved
        p1 : bool
            Whether to maintain symmetry elements or return a P1 symmetry structure
        Returns
        -------
        None.
    
        """
        self.center_on_unit_cell()
        atom_table = self.make_atom_table()
        if self.space_group is not None and self.symops is not None and p1==False:
            fu.write_cif(filepath, self.cell_lengths, self.cell_angles, atom_table, self.graph, self.space_group, self.symops)
        else:
            fu.write_cif(filepath, self.cell_lengths, self.cell_angles, atom_table, self.graph)

        

    def writetoxyz(self,filepath):
        """
        Write Structure to an xyz file from atom types and positions

        Parameters
        ----------
        filepath : str
            Where to save the xyz file

        Returns
        -------
        None.

        """
        atom_table = self.make_atom_table()
        atom_table.loc[:,['_atom_site_fract_x','_atom_site_fract_y','_atom_site_fract_z']] = fu.get_cartesian_coordinates(atom_table, self.cell_vectors)
        
        file_str = f'{len(atom_table)}\n'
        file_str += os.path.basename(filepath) + '\n'
        index = atom_table.index.tolist()
        for atom in index:
            file_str+=f"{atom_table.loc[atom,'_atom_site_type_symbol'] : <6}"
            file_str+=f"{atom_table.loc[atom,'_atom_site_fract_x'] : <10}"
            file_str+=f"{atom_table.loc[atom,'_atom_site_fract_y'] : <10}"
            file_str+=f"{atom_table.loc[atom,'_atom_site_fract_z'] : <10}"
            file_str+="\n"
        
        with open(filepath,'w') as f:
            f.write(file_str)








