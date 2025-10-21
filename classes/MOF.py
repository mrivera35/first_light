#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug  7 10:00:17 2025

@author: mattrivera
"""

from typing import List, Optional
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.spatial import Voronoi
from scipy.spatial.distance import cdist
import networkx as nx
import copy
import os
import glob
import random

from first_light.classes.Structure import Structure
from first_light.classes.Atom import Atom
from first_light.utils import file_utils as fu 
from first_light.utils import atomic
from first_light.utils import geometry


file_dir = os.path.dirname(os.path.realpath(__file__))


class MOF(Structure):
    """
    Child class of the first_light.Structure for doing operations that are 
    specific to MOFs
    """
    
    def __init__(self):
        super().__init__()
    
    
    def delete_linker(self,labels,cap=True,relabel=True):
        """
        Removes all the atoms of a linker and caps replaces the metal coordination 
        sites with water if cap=True

        Parameters
        ----------
        labels : list of str
            List of the linker atoms to remove
        cap : bool
            Whether to cap the metal sites with water or leave them open
        relabel : bool
            Whether to relabel remaining atoms after deleting linker atoms.
            Default is True

        Returns
        -------
        None.

        """
        if cap == True:
            # Read in water and get the label of the oxygen atom
            water_path = file_dir + '/../materials/substructures/solvent/water.xyz'
            water = Structure()
            water.readfromxyz(water_path)
            for i,atom in enumerate(water.atoms):
                if atom.sym == 'O':
                    o_label = atom.name   
            
            # Find the metal-coordinating atoms on the linker
            coord_atom_labels = self.find_coord_atoms()
            coord_atoms = []
            for a in self.atoms:
                if a.name in coord_atom_labels and a.name in labels:
                    coord_atoms.append(a)
            
            
            # Find the metals that the linker was coordinating to, how many coordination
            # sites will need to be filled with a water in each, and the bond direction
            # to align the water along
            metal_coord_nums = {}
            for a in coord_atoms:
                bonded_atoms = [self.get_atom(x) for x in self.get_bonded_atoms(a.name)]
                for b in bonded_atoms:
                    if b.sym in atomic.METALS_SYM:
                        vector = np.array(b.xyz)-np.array(a.xyz)
                        direction = vector/np.linalg.norm(vector)
                        if b.name not in list(metal_coord_nums.keys()):
                            metal_coord_nums[b.name] = [1, [direction]]
                        else:
                            metal_coord_nums[b.name][0] += 1
                            metal_coord_nums[b.name][1].append(direction)
     
        # Delete all the linker atoms
        self.del_atoms(labels,update_labels=relabel)

        if cap == True:
            # Add a water to the newly vacant metal sites along the same bond vector
            # previously occupied by the linker coordinating atoms
            for metal in list(metal_coord_nums.keys()):
                for i in range(metal_coord_nums[metal][0]):    
                    self.add_substructure(water,method='bonded',main_connecting_atom=metal,
                                          substructure_connecting_atom=o_label, bonding_vector=metal_coord_nums[metal][1][i])

        
        # Better to do this outside the function. Can lead to errors with highly fragmented structures
        # Remove any fragments that were created
        # atom_table = self.make_atom_table()
        # updated_atom_table, self.graph, store= fu.delete_nonbound_atoms(atom_table, self.graph, delete_metals=True)
        # atoms = []
        # for i in range(self.natoms):   
        #     if self.atoms[i].name in updated_atom_table.index.tolist():
        #         atoms.append(self.atoms[i])
        # self.atoms = atoms
        
        self.natoms = len(self.atoms)
        self.mass = np.sum([a.mass for a in self.atoms])
        self.make_graph()
        self.update_labels()
       

    def delete_metal(self):
        """
        Randomly deletes a metal and caps the linker coordinating atoms with hydrogen

        Returns
        -------
        None.

        """
        # Find the metals in the MOF
        metal_labels = []
        metal_atoms = []
        for atom in self.atoms:
            if atom.sym in atomic.METALS_SYM:
                metal_labels.append(atom.name)
                metal_atoms.append(atom)
        
        # Select a metal at random to delete
        index = random.randint(0,len(metal_atoms)-1)
        to_delete = metal_labels[index]
        
        # Find the linker atoms that the metal was coordinating to
        coord_atom_labels = self.find_coord_atoms()
        coord_atoms = []
        for a in self.atoms:
            if a.name in coord_atom_labels:
                coord_atoms.append(a)
        
        to_cap = []
        to_cap_labels = []
        for a in coord_atoms:
            bonded_atoms = [self.get_atom(x) for x in self.get_bonded_atoms(a.name)]
            for b in bonded_atoms:
                if b.name == to_delete:
                    to_cap.append(a)
                    to_cap_labels.append(a.name)
        
        # Delete the metal
        self.del_atom(to_delete)
        
        # Convert the coordinates to Cartesian
        for atom in self.atoms:
            atom.xyz = np.matmul(atom.xyz, self.cell_vectors)
        
        # Cap the coordinating atoms with hydrogen
        for i,atom in enumerate(to_cap_labels):
            hydrogen = Atom(Sym='H',name=f'H{i}A',xyz=[0,0,0])
            main_bonded_atoms = self.get_bonded_atoms(atom)
            main_bond_vectors = []
            for atom in self.atoms:
                if atom.name in main_bonded_atoms:
                    main_bond_vectors.append(np.array(atom.xyz)-np.array(to_cap[i].xyz))
            main_bisector = geometry.vector_bisector(main_bond_vectors)
            bond_length = to_cap[i].rad + hydrogen.rad
            hydrogen.xyz = geometry.move_point(hydrogen.xyz, -1*main_bisector, bond_length)
            self.translate_all(-1*np.array(to_cap[i].xyz))
            self.add_atom(hydrogen)
            self.add_bond(to_cap_labels[i], f'H{i}A')
            
        # Convert coordinates back to fractional
        for atom in self.atoms:
            atom.xyz = fu.cartesian_to_fractional(atom.xyz, self.cell_vectors)             
        
        # # Remove any fragments that were created
        # self.make_graph()
        # atom_table = self.make_atom_table()
        # updated_atom_table, self.graph, store= fu.delete_nonbound_atoms(atom_table, self.graph, delete_metals=True)
        # atoms = []
        # for i in range(self.natoms):   
        #     if self.atoms[i].name in updated_atom_table.index.tolist():
        #         atoms.append(self.atoms[i])
        # self.atoms = atoms
        self.natoms = len(self.atoms)
        self.mass = np.sum([a.mass for a in self.atoms])
        self.make_graph()
        self.update_labels()

    # def detach_linker(self,linker):
    #     """
    #     Randomly detaches one coordination point between the linker and metal. 
    #     Rotates the linker connecting atom to be out of the way and caps the 
    #     open metal site with water.

    #     Parameters
    #     ----------
    #     linker : list of str
    #         Labels of the linker atoms 

    #     Returns
    #     -------
    #     None.

    #     """
    #     # Read in water and get the label of the oxygen atom
    #     water_path = file_dir + '/../materials/substructures/solvent/water.xyz'
    #     water = Structure()
    #     water.readfromxyz(water_path)
    #     for i,atom in enumerate(water.atoms):
    #         if atom.sym == 'O':
    #             o_label = atom.name   
        
    #     # Find the metal-coordinating atoms on the linker
    #     coord_atom_labels = self.find_coord_atoms()
    #     coord_atoms = []
    #     for a in self.atoms:
    #         if a.name in coord_atom_labels and a.name in linker:
    #             coord_atoms.append(a)
            
    #     # Randomly select the first metal-coordinating atom, find the metal that
    #     # it was attached to and the bond direction to align water along
    #     metal_coord_nums = {}
    #     a = coord_atoms[0]
    #     bonded_atoms = [self.get_atom(x) for x in self.get_bonded_atoms(a.name)]
    #     for b in bonded_atoms:
    #         if b.sym in METALS_SYM:
    #             vector = np.array(b.xyz)-np.array(a.xyz)
    #             direction = vector/np.linalg.norm(vector)
    #             if b.name not in list(metal_coord_nums.keys()):
    #                 metal_coord_nums[b.name] = [1, [direction]]
    #             else:
    #                 metal_coord_nums[b.name][0] += 1
    #                 metal_coord_nums[b.name][1].append(direction)
        
        
    #     # Add a water to the metal site along the same bond vector
    #     # previously occupied by the linker coordinating atoms
    #     for metal in list(metal_coord_nums.keys()):
    #         for i in range(metal_coord_nums[metal][0]):    
    #             self.add_substructure(water,method='bonded',main_connecting_atom=metal,
    #                                   substructure_connecting_atom=o_label, bonding_vector=metal_coord_nums[metal][1][i])
        
    #     # Cap the linker coordinating atom with a hydrogen and rotate out of the way
    #     hydrogen = Atom(Sym='H',name=f'H{i}A',xyz=[0,0,0])
    #     main_bonded_atoms = self.get_bonded_atoms(a)
    #     main_bond_vectors = []
    #     for atom in self.atoms:
    #         if atom.name in main_bonded_atoms:
    #             main_bond_vectors.append(np.array(atom.xyz)-np.array(a.xyz))
    #     main_bisector = geometry.vector_bisector(main_bond_vectors)
    #     bond_length = a.rad + hydrogen.rad
    #     hydrogen.xyz = geometry.move_point(hydrogen.xyz, -1*main_bisector, bond_length)
    #     self.translate_all(-1*np.array(a.xyz))
    #     self.add_atom(hydrogen)
        


    def porefill_guest(self,fill_with,pores,fill_order='ordered'):
        """
        Places a guest molecule in a random pore. Iterates over the list of pores
        unless a location where the species can be placed without causing atomic 
        overlap is found. Note that the position and orientation
        of the guest molecule are not optimized so a quick MD relaxation may be
        required.

        Parameters
        ----------
        fill_with : str
            What species to insert into the pore. Valid values are in the 
            materials.substructures.solvent and materials.substructures.gas
            directories
        pores : list of np.array
            List of coordinates of pore locations. 
        fill_order : str
            Whether to randomly iterate over pores ('random'; slower) or start with pore
            locations that are farthest from atomic positions ('ordered'; faster).
            Valid values are 'random' and 'ordered'. Default is 'ordered'

        Returns
        -------
        None.

        """
        # Get the xyz file path of the desired guest molecule
        solvent_path = file_dir + '/../materials/substructures/solvent/*.xyz'
        gas_path = file_dir + '/../materials/substructures/gas/*.xyz'
        possible_guests = glob.glob(solvent_path) + glob.glob(gas_path)
        guest_names = [os.path.basename(x) for x in possible_guests]
        if fill_with+'.xyz' not in guest_names:
            print(f'Invalid guest selected! Options are: {guest_names}')
        else:
            for i in range(len(guest_names)):
                if fill_with in guest_names[i]:                   
                    guest_path = possible_guests[i]
                    break
        
        # Create a Structure of the guest molecule
        guest = Structure()
        guest.readfromxyz(guest_path)
        guest.calc_center_of_mass()
        
        # Randomly iterate over the possible pore locations until a suitable
        # (not overlap inducing, NOT necessarily 'ideal') location is found
        if fill_order == 'random':
            rand_list = list(range(0,len(pores)))
            random.shuffle(rand_list)
            for i in rand_list:
                attempt = self.add_substructure(guest,method='free', coords=pores[i])
                if attempt == True:
                    break
                else:
                    continue
        
        # Or start from the biggest pore (defined as having the farthest distance
        # from its closest atom) and work your way down
        elif fill_order == 'ordered':
            coords = np.array([a.xyz for a in self.atoms])
            # Find distances between pore location and atomic coords
            distances = pd.DataFrame(cdist(pores, coords))
            # Find the distance to the closest atom to each pore location
            min_distances = distances.min(axis=1)
            # Sort so the farthest distance is first
            farthest_dists = min_distances.sort_values(ascending=False)
            for i in range(len(farthest_dists)):
                attempt = self.add_substructure(guest,method='free', coords=pores[farthest_dists.index.values[i]])
                if attempt == True:
                    break
                else:
                    continue
            if i == len(farthest_dists):
                print('No suitable pore found to hold linker.')
        else:
            print('Invalid fill_with argument. Please select either ordered or random.')

    
    def porefill_linker(self,linker,pores,fill_order='ordered'):
        """
        Places a linker molecule in a random pore. Iterates over the list of pores
        unless a location where the species can be placed without causing atomic 
        overlap is found. Note that the position and orientation
        of the guest molecule are not optimized so a quick MD relaxation may be
        required.

        Parameters
        ----------
        linker : list of str
            Labels of the linker atoms
        pores : list of np.array
            List of coordinates of pore locations. 
        fill_order : str
            Whether to randomly iterate over pores ('random'; slower) or start with pore
            locations that are farthest from atomic positions ('ordered'; faster).
            Valid values are 'random' and 'ordered'. Default is 'ordered'
        
        Returns
        -------
        None.

        """
        # Create a separate Structure of the linker molecule        
        linker_structure = Structure()
        linker_structure.cell_lengths = self.cell_lengths[:]
        linker_structure.cell_angles = self.cell_angles[:]
        linker_structure.cell_vectors = fu.calc_cell_vectors(self.cell_lengths, self.cell_angles)
        for atom in self.atoms:
            if atom.name in linker:
                new_atom = Atom(Sym=atom.sym,name=atom.name,xyz=np.matmul(atom.xyz, linker_structure.cell_vectors))
                linker_structure.add_atom(new_atom)
        linker_structure.make_graph(fractional=False)
        
        # Find which atoms were metal coordinating and cap with a hydrogen 
        mc_atom_labels = [x for x in linker if x in self.find_coord_atoms()]
        mc_atoms = []
        for atom in linker_structure.atoms:
            if atom.name in mc_atom_labels:
                mc_atoms.append(atom)
        
        for i,atom in enumerate(mc_atom_labels):
            hydrogen = Atom(Sym='H',name=f'H{i}A',xyz=[0,0,0])
            main_bonded_atoms = linker_structure.get_bonded_atoms(atom)
            main_bond_vectors = []
            for atom in linker_structure.atoms:
                if atom.name in main_bonded_atoms:
                    main_bond_vectors.append(np.array(atom.xyz)-np.array(mc_atoms[i].xyz))
            main_bisector = geometry.vector_bisector(main_bond_vectors)
            bond_length = mc_atoms[i].rad + hydrogen.rad
            hydrogen.xyz = geometry.move_point(hydrogen.xyz, -1*main_bisector, bond_length)
            linker_structure.translate_all(-1*np.array(mc_atoms[i].xyz))
            linker_structure.add_atom(hydrogen)
        linker_structure.calc_center_of_mass()
        
        if fill_order == 'random':
            # Randomly iterate over the possible pore locations until a suitable
            # (not overlap inducing, NOT necessarily 'ideal') location is found
            pore_list = list(range(0,len(pores)))
            random.shuffle(pore_list)
            for i in pore_list:
                attempt = self.add_substructure(linker_structure,method='free', coords=pores[i])
                if attempt == True:
                    break
                else:
                    continue
        
        elif fill_order == 'ordered':
            coords = np.array([a.xyz for a in self.atoms])
            # Find distances between pore location and atomic coords
            distances = pd.DataFrame(cdist(pores, coords))
            # Find the distance to the closest atom to each pore location
            min_distances = distances.min(axis=1)
            # Sort so the farthest distance is first
            farthest_dists = min_distances.sort_values(ascending=False)
            for i in range(len(farthest_dists)):
                attempt = self.add_substructure(linker_structure,method='free', coords=pores[farthest_dists.index.values[i]])
                if attempt == True:
                    break
                else:
                    continue
            if i == len(farthest_dists):
                print('No suitable pore found to hold linker.')
        else:
            print('Invalid fill_with argument. Please select either ordered or random.')

    
    def identify_possible_pores(self):
        """
        Estimates the location of pores in the MOF by generating a Voronoi diagram,
        placing an N2 atom at the coordinates and checking for overlap with any
        other atoms. Note that this is not rigorous so results should be sanity-checked
        
        Returns
        -------
        possible_pores : list of np.array
            Coordinates of possible pore locations. Note that a lot of these will
            probably be close to each other and/or overlap with atomic radii distances

        """
        # Put all atomic coordinates into a list and convert to Cartesian coordinates
        self.center_on_unit_cell()
        all_coords = []
        for atom in self.atoms:
            all_coords.append(atom.xyz)
        all_coords = np.array(all_coords)
        all_coords = np.matmul(all_coords, self.cell_vectors)
        
        # Perform Voronoi tessalation to get Voronoi vertices
        voro = Voronoi(all_coords)
        voro_vert = voro.vertices
        
        # Filter out vertices that are outside the unit cell
        inv_lattice = np.linalg.inv(self.cell_vectors)
        frac_coords = np.dot(voro_vert,inv_lattice)      
        mask1 = np.all((0 <= frac_coords) & (frac_coords <= 1),axis=1)
        voro_vert = voro_vert[mask1]

        # Filter out vertices that are within 4 A of an atom
        distances = cdist(voro_vert, all_coords)
        mask2 = np.all(np.array(distances) > 2.5, axis=1)   
        voro_vert = voro_vert[mask2]

        # Filter out vertices that are within 4 A of each other
        distances = cdist(voro_vert, voro_vert)
        np.fill_diagonal(distances, np.inf)
        mask = np.ones(len(voro_vert), dtype=bool)
        for i in range(len(voro_vert)):
            if not mask[i]:
                continue
            close = np.where(distances[i] < 3)[0]
            mask[close] = False
        voro_vert = voro_vert[mask]
               
        return voro_vert
        
    
    def find_all_linkers(self):
        """
        Find all linkers in the MOF by removing metals and identifying connected 
        components with scipy.sparse.csgraph

        Returns
        -------
        linker_list : dict
            Dict of all linkers in the MOF

        """
        # Make a copy of self
        self_copy = copy.deepcopy(self)
        
        # Remove all metal atoms
        to_remove = []
        for i,atom in enumerate(self_copy.atoms):
            if atom.sym in atomic.METALS_SYM:
                to_remove.append(atom.name)
        self_copy.del_atoms(to_remove)
        
        # Make an adjacency matrix        
        copy_atom_table = self_copy.make_atom_table()
        copy_adj_mat = fu.adjacency_matrix_from_atom_table(copy_atom_table, cell_vectors=self_copy.cell_vectors)
        
        graph = sparse.csr_array(copy_adj_mat.to_numpy())
        n_components, component_labels = sparse.csgraph.connected_components(csgraph=graph, directed=False, return_labels=True)
        
        # Create a dict where the keys are component labels and values are a list of the 
        # atom labels in that component
        all_linkers = {}
        for i in range(n_components):
            atom_labels = []      
            for j in range(len(component_labels)):
                if component_labels[j] == i:
                    atom_labels.append(copy_adj_mat.index[j])
            all_linkers[i] = (len(atom_labels),atom_labels)
            
        # Remove any single atom entries in the dict
        for i in range(len(all_linkers.keys())):
            if all_linkers[i][0] == 1:
                del (all_linkers[i])             
        
        return all_linkers
        
    
    def find_all_sbus(self):
        """
        Finds all SBUs in the MOF by finding metals and atoms directly connected to
        metals. Returns a dict of where entries are (len(sbu), [atoms in sbu]). 

        Returns
        -------
        sbu_list : dict
            Dict of all SBUs in the MOF

        """
        # Find all metals in MOF
        metal_list = [a.name for a in self.atoms if a.sym in atomic.METALS_SYM]
        
        # Find all the atoms that are bonded to metals
        metals_and_coord_atoms = {}
        for metal in metal_list:
            metals_and_coord_atoms[metal] = self.get_bonded_atoms(metal)
        
        # Build a sub-adjacency matrix of the metals and their connecting atoms
        # Make a list of all the metals and their coordinating atoms
        sub_list = set(metals_and_coord_atoms.keys())
        for metal in list(metals_and_coord_atoms.keys()):
            sub_list.update(metals_and_coord_atoms[metal])      

        # Create a Structure object from the list
        sbu_sub_structures = Structure()
        sub_list = list(sub_list)
        sub_atom_list = []
        for atom in self.atoms:
            if atom.name in sub_list:
                sub_atom_list.append(atom)
        sbu_sub_structures.add_atoms(sub_atom_list)
        
        # Use the Structure object to make an adjacency matrix
        sbu_atom_table = sbu_sub_structures.make_atom_table()
        sbu_adj_mat = fu.adjacency_matrix_from_atom_table(sbu_atom_table, cell_vectors=self.cell_vectors)
        
        # Identify separate sbus
        graph = sparse.csr_array(sbu_adj_mat.to_numpy())
        n_components, component_labels = sparse.csgraph.connected_components(csgraph=graph, directed=False, return_labels=True)

        # Create a dict where the keys are component labels and values are a list of the 
        # atom labels in that component
        all_sbus = {}
        for i in range(n_components):
            atom_labels = []
            for j in range(len(component_labels)):
                if component_labels[j] == i:
                    atom_labels.append(sbu_adj_mat.index[j])
            all_sbus[i] = (len(atom_labels),atom_labels)
        
        return all_sbus
    
    
    def find_coord_atoms(self):
        """
        Finds the metal-coordinating atoms in the MOF, defined as being present in 
        both an SBU and a linker

        Returns
        -------
        all_coord_atoms : list
            List of the labels of all metal-coordinating atoms

        """
        # Find all the sbu and linker atoms
        all_sbus = self.find_all_sbus()
        all_linkers = self.find_all_linkers()
        
        # Convert to sets of unique atoms in each
        sbu_atoms = []
        sbu_atoms.extend(all_sbus[x][1] for x in list(all_sbus.keys()))
        sbu_atoms = set(sum(sbu_atoms,[]))
        linker_atoms = []
        linker_atoms.extend(all_linkers[x][1] for x in list(all_linkers.keys()))
        linker_atoms = set(sum(linker_atoms,[]))
        
        # Find the overlap between the two sets
        all_coord_atoms = list(sbu_atoms.intersection(linker_atoms))
        return all_coord_atoms
               
        

    def find_unique_components(self, all_components):
        """
        Finds the unique components in a list of components by subgraph matching.
        For example, find_all_sbus will return all sbus in a MOF, but they're 
        probably not all truly unique. This function returns a dict of only the 
        unique structures

        Parameters
        ----------
        all_components : dict
            Dict of the all the components of a given kind in the MOF from one 
            of the find_x functions
        
        Returns
        -------
        unique_components : dict
            Same structure as all_components but with only unique structures

        """
        # Find largest component
        max_n = 0
        for comp in list(all_components.keys()):
            if all_components[comp][0] > max_n:
                max_n = all_components[comp][0]
                max_n_key = comp
        
        # Create a graph of the largest component
        largest_graph = self.graph.loc[all_components[max_n_key][1],all_components[max_n_key][1]]
        # Relabel indeces and columns with just atom types
        a_types = []
        for i in range(len(self.atoms)):
            if self.atoms[i].name in all_components[max_n_key][1]:
                a_types.append(self.atoms[i].sym)
        # Create networkx graph
        largest_graph = nx.from_numpy_array(largest_graph.to_numpy())
        for node, atom_type in zip(largest_graph.nodes, a_types):
            largest_graph.nodes[node]["label"] = atom_type
            
        # Iterate over other components and see if they're a subgraph, if not
        # add them to unique_components
        unique_components = {max_n_key: all_components[max_n_key]}
        for comp in list(all_components.keys()):
            if comp != max_n_key:
                # Create the component subgraph
                subgraph = self.graph.loc[all_components[comp][1],all_components[comp][1]]
                a_types = []
                for i in range(len(self.atoms)):
                    if self.atoms[i].name in all_components[comp][1]:
                        a_types.append(self.atoms[i].sym)
                subgraph = nx.from_numpy_array(subgraph.to_numpy())
                for node, atom_type in zip(subgraph.nodes, a_types):
                    subgraph.nodes[node]["label"] = atom_type
                # Check if sbu is a subgraph of the largest graph
                matcher = nx.isomorphism.GraphMatcher(largest_graph, subgraph, node_match=nx.isomorphism.categorical_node_match("label", None))
                if matcher.subgraph_is_isomorphic() == False:
                     unique_components[comp] = all_components[comp]
        
        return unique_components
                    
    
    def make_supercell(self, cell_transformation):
        """
        Converts the first_light MOF to a pymatgen Structure and uses the 
        pymatgen make_supercell function to create extend the cell then converts
        back to a first_light MOF object

        Parameters
        ----------
        cell_transformation : tuple
            How many to extend the cell along each cell vector. Shape is (3,)
        Returns
        -------
        None.

        """
        # Convert fl MOF object to pymatgen Structure
        pmg_structure = self.make_pymatgen()
        # Use pymatgen's make_supercell function
        pmg_structure.make_supercell(cell_transformation)
        
        # Remake the MOF object from the pymatgen Structure information
        self.cell_lengths = pmg_structure.lattice.abc
        self.cell_angles = pmg_structure.lattice.angles
        self.natoms = len(pmg_structure.species)
        species = pmg_structure.species
        atoms = []
        mass = 0
        type_counts = {}
        for i in range(len(species)):
            a_type = species[i].symbol
            a_coords = pmg_structure.frac_coords[i]
            mass += atomic.MASS[a_type]
            # Make sure all atom labels are unique
            if a_type not in type_counts.keys():
                type_counts[a_type] = 1
            else:
                type_counts[a_type] += 1
            atoms.append(Atom(Sym=a_type,xyz=a_coords,name=str(i)))
        self.atoms = atoms   
        self.mass = mass
        
        # Make the MOF graph attribute
        atom_table = self.make_atom_table()
        cell_vectors = fu.calc_cell_vectors(self.cell_lengths, self.cell_angles)
        self.graph = fu.adjacency_matrix_from_atom_table(atom_table, cell_vectors=cell_vectors)
        self.update_labels()
        
        # Remove any overlapping atoms that were created when making the supercell
        # and update/rebuild relevant attributes accordingly
        # atom_table.index = self.graph.index
        # updated_atom_table, self.graph = fu.find_and_remove_overlap(atom_table,self.graph, cell_vectors)
        # self.natoms = len(updated_atom_table)
        # atoms = []
        # mass = 0
        # type_counts = {}
        # for i in range(len(updated_atom_table)):
        #     a_type = updated_atom_table.loc[updated_atom_table.index[i],'_atom_site_type_symbol']
        #     a_coords = updated_atom_table.loc[updated_atom_table.index[i],['_atom_site_fract_x','_atom_site_fract_y','_atom_site_fract_z']]
        #     mass += atomic.MASS[a_type]
        #     # Make sure all atom labels are unique
        #     if a_type not in type_counts.keys():
        #         type_counts[a_type] = 1
        #     else:
        #         type_counts[a_type] += 1
        #     atoms.append(Atom(Sym=a_type,xyz=a_coords,name=a_type + f'{type_counts[a_type]}'))
        # self.atoms = atoms   
        # self.mass = mass
        # self.update_labels()

        return
    
    
    def coarse_grain(self):
        """
        Takes a MOF structure and coarse grains it by finding pre-specified substructures
        and everything left over after removing the pre-specified substructures and metal
        atoms and converting them into nodes and a corresponding adjacency matrix.
        
        Returns
        -------
        coarse_nodes : dict
            Dict containing all the coarse-grained nodes in the MOF. Keys are 
            sequential numbers. Items are tuples. The first element is the name
            of the substructure (if applicable, N/A otherwise). The second is a 
            list of the labels of the atoms in the node.
        coarse_am : numpy.array
            N nodes x N nodes adjacency matrix 

        """
        ### Make a copy to work off of
        self_copy = copy.deepcopy(self)
        self_copy.make_atom_table()
        self_copy.make_graph()
        self_copy2 = copy.deepcopy(self_copy)
        
        ### Iterate over non-metal fragements to find all substructures
        all_nodes = {}
        all_substructure_atoms = []
        # Solvents, remove after finding
        subs = fu.find_substructures(self_copy.atom_table, self_copy.cell_vectors,substructure_type='solvent',
                                     include_H=True,adjacency_matrix=self_copy.graph)
        for key,item in subs.items():
            all_nodes[len(all_nodes.keys())] = item
        self_copy.del_atoms(all_substructure_atoms,update_labels=False)
        # Linker body
        subs = fu.find_substructures(self_copy.atom_table, self_copy.cell_vectors,substructure_type='mof_linker_body',
                                     include_H=False,adjacency_matrix=self_copy.graph)
        for key,item in subs.items():
            all_nodes[len(all_nodes.keys())] = item
            all_substructure_atoms.extend(item[1])
        # Linker functional groups
        subs = fu.find_substructures(self_copy.atom_table, self_copy.cell_vectors,substructure_type='mof_linker_functional_group',
                                     include_H=True,adjacency_matrix=self_copy.graph)
        for key,item in subs.items():
            all_nodes[len(all_nodes.keys())] = item
            all_substructure_atoms.extend(item[1])

        ### Add all metal atoms to the node lists and remove
        metals = []
        for a in self_copy.atoms:
            if a.sym in atomic.METALS_SYM:
                all_nodes[len(all_nodes.keys())] = (a.sym, [a.name])
                metals.append(a.name)
        self_copy.del_atoms(metals,update_labels=False)
        
        ### Remove atoms from pre-assigned substructures and assign remaining fragments
        ### to nodes
        self_copy.del_atoms(all_substructure_atoms,update_labels=False)
        if len(self_copy.atoms) > 0:
            self_copy.make_atom_table()
            self_copy.make_graph()
            components_dict = fu.identify_connected_components(self_copy.graph)
            for key, item in components_dict.items():
                all_nodes[len(all_nodes.keys())] = (f'Unknown{key}', item[1])
        
        ### Iterate over nodes and remove any that are overlapping based on the 
        ### coordinates of their center of mass
        coms = []
        to_remove = []
        for label, node in reversed(all_nodes.items()):
            s = Structure()
            for a in node[1]:
                s.add_atom(self.get_atom(a))
            s.calc_center_of_mass()
            com = np.array(np.matmul(s.com,self.cell_vectors)).reshape(1,3)
            if any(cdist(com,x)<1 for x in coms):
                to_remove.append(label)
            else:
                coms.append(com)
        for key in to_remove:
            all_nodes.pop(key)
        # Remove any atoms not assigned to a node
        all_atoms = []
        for key,item in all_nodes.items():
            all_atoms.extend(item[1])
        for atom in self_copy2.atoms:
            if atom.name not in all_atoms:
                self_copy2.del_atoms(atom.name,update_labels=False)
        
        # Create a networkx graph from the full structure
        full_structure = nx.from_pandas_adjacency(self_copy2.graph)
        types = list(self_copy2.atom_table.loc[:, '_atom_site_type_symbol'])
        labels = self_copy2.atom_table.index.tolist()
        for node, atom_type, label in zip(full_structure.nodes, types, labels):
            full_structure.nodes[node]["atom_type"] = atom_type
            full_structure.nodes[node]["atom_label"] = label       
        
        # Re-index all_nodes to ensure contiguous IDs
        normalized_nodes = {}
        id_map = {}
        for new_id, (old_id, (typ, atoms)) in enumerate(all_nodes.items()):
            normalized_nodes[new_id] = (typ, atoms)
            for atom in atoms:
                id_map[atom] = new_id
        
        # Build coarse-grained graph
        CG = nx.Graph()
        CG.add_nodes_from(normalized_nodes.keys())      
        for a, b in full_structure.edges():
            if a not in id_map or b not in id_map:
                continue  # skip deleted atoms
            cg_a = id_map[a]
            cg_b = id_map[b]
            if cg_a != cg_b:
                CG.add_edge(cg_a, cg_b)
        
        coarse_am = nx.to_numpy_array(CG)
        
        # Relabel keys in all_nodes so they're sequential numbers
        coarse_nodes = {}
        for i,key in enumerate(list(all_nodes.keys())):
            coarse_nodes[i] = all_nodes.pop(key)
            
        return coarse_nodes, coarse_am
        
        
        
        
        
        
        
        
        
        
    
    
    