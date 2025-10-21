#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Feb 25 10:56:22 2025

@author: mattrivera
"""
import os
import numpy as np
import networkx as nx
import pandas as pd
import itertools
from scipy.spatial import distance_matrix
from scipy import sparse
import subprocess

from pymatgen.io.cif import CifParser

from first_light.utils.atomic import COVALENT_RADII, MASS, METALS_SYM
from first_light.utils import geometry
from first_light.classes.Atom import Atom 


file_dir = os.path.dirname(os.path.realpath(__file__))


def get_fractional_coords(atom_table):
    """
    Gets a list of tuples of the fractional coordinates of the atoms

    Parameters
    ----------
    atom_table : pandas DataFrame
        Table with all of the information that is available about the atoms in the CIF. 
        Shape is N_atoms x N_parameters-1 given in CIF 

    Returns
    -------
    fcoords: np.array
        List of (x,y,z) tuples of atom positions

    """
    fcoords = []
    for i in range(len(atom_table)):
        label = atom_table.index[i]
        position = (atom_table.loc[label,'_atom_site_fract_x'],
                    atom_table.loc[label,'_atom_site_fract_y'],
                    atom_table.loc[label,'_atom_site_fract_z'])
        fcoords.append(position) 
    return np.array(fcoords)



def remove_duplicate_atoms(atom_table):
    """
    Removes duplicate atoms with the same position as an atom with a higher index

    Parameters
    ----------
    atom_table : pandas DataFrame
        Table with all of the information that is available about the atoms in the CIF. 
        Shape is N_atoms x N_parameters-1 given in CIF 

    Returns
    -------
    updated_atom_table : pandas DataFrame
        Original atom matrix but with duplicate atoms removed

    """
    fcoords = get_fractional_coords(atom_table)
    # Get the unique fractional coordinate 3-tuples.
    fcoords_trim, indices = np.unique(fcoords, axis=0, return_index=True)
    # Get atom matrix with only unique coordinates
    updated_atom_table = atom_table.iloc[np.sort(indices),:]        
    return updated_atom_table        


def remove_atoms(to_remove, atom_table):
    """
    Removes desired atoms from atom_table

    Parameters
    ----------
    to_remove : list of str
        List of the atom labels to remove from the atom_table and adjacency_matrix
    atom_table : pandas DataFrame
        Table with all of the information that is available about the atoms in the file
        Shape is N_atoms x N_parameters-1 given in CIF 

    Returns
    -------
    atom_table : pandas DataFrame
        Original atom table but with desired atoms removed

    """
    for atom in to_remove:
        atom_table = atom_table.drop(str(atom),axis=0)
    
    return atom_table
    

def calc_cell_vectors(cell_lengths, cell_angles):
    """
    Calculates cell representation vectors from lattice constants

    Parameters
    ----------
    cell_lengths : list of float
        a,b, and c cell lengths 
    cell_angles : list of float
        alpha, beta, and gamma, cell angles

    Returns
    -------
    cell : np.array
        The three Cartesian vectors representing the edges of the crystal cell. 
        Shape is (3,3).

    """
    a_mag, b_mag, c_mag = cell_lengths
    alpha, beta, gamma = [x * np.pi/180 for x in cell_angles] # Converting the angles to radians from degrees.
    a_vec = np.array([a_mag, 0.0, 0.0]) # a_vec is taken to be along the x axis
    b_vec = np.array([b_mag * np.cos(gamma), b_mag * np.sin(gamma), 0.0]) # See this depiction of lattice parameters for reasoning behind these equations. https://www.doitpoms.ac.uk/tlplib/crystallography3/parameters.php. b_vec is taken to be in the X-Y plane.
    c_x = c_mag * np.cos(beta)
    c_y = c_mag * (np.cos(alpha) - np.cos(gamma) * np.cos(beta)) / np.sin(gamma) # You have to use a matrix to convert. This is derived in most textbooks on crystallography, such as McKie & McKie 'Essentials of Crystallography'. https://chemistry.stackexchange.com/questions/136836/converting-fractional-coordinates-into-cartesian-coordinates-for-crystallography
    c_vec = np.array([c_x, c_y, (c_mag**2 - c_x**2 - c_y**2)**0.5]) # c_x**2 + c_y**2 + c_z**2 = c_mag**2
    cell = np.array([a_vec, b_vec, c_vec])
    return cell


def cell_parameters_from_vectors(a, b, c):
    """
    Calculates cell lengths and angles from cell vectors.

    Parameters
    ----------
    a : numpy array of shape (3,)
        Cell vector a 
    b: numpy array of shape (3,)
        Cell vector b
    c: numpy array of shape (3,)
        Cell vector c

    Returns
    -------
    A tuple containing:
        - cell lengths (a, b, c)
        - cell angles (alpha, beta, gamma) in degrees
    """
    a_len = np.linalg.norm(a)
    b_len = np.linalg.norm(b)
    c_len = np.linalg.norm(c)

    alpha = np.degrees(np.arccos(np.dot(b, c) / (b_len * c_len)))
    beta = np.degrees(np.arccos(np.dot(a, c) / (a_len * c_len)))
    gamma = np.degrees(np.arccos(np.dot(a, b) / (a_len * b_len)))

    return (a_len, b_len, c_len), (alpha, beta, gamma)


def cartesian_to_fractional(cart_coords, cell_vectors):
    """
    Converts from Cartesian coordinates to fractional coordinates

    Parameters
    ----------
    cart_coords : np.array
        Cartesian coordinates to be converted
    cell_vectors : np.array
        The three Cartesian vectors representing the edges of the crystal cell. 
        Shape is (3,3).

    Returns
    -------
    frac_coords : np.array
        Converted fractional coordinates

    """
    return np.dot(cart_coords,np.linalg.inv(cell_vectors))


def get_cartesian_coordinates(atom_table, cell_vectors):
    """
    Converts fractional atomic coordinates in the CIF to Cartesian xyz coordinates

    Parameters
    ----------
    atom_table : pandas DataFrame
        Table with all of the information that is available about the atoms in the CIF. 
        Shape is N_atoms x N_parameters-1 given in CIF
    cell_vectors : np.array
        The three Cartesian vectors representing the edges of the crystal cell. 
        Shape is (3,3).
        
    Returns
    -------
    cart_coords : np.array
        The Cartesian coordinates of the crystal atoms. Shape is (number of atoms, 3).

    """
    fcoords = get_fractional_coords(atom_table)
    cart_coords = np.matmul(fcoords, cell_vectors)
    return cart_coords



def adjacency_matrix_from_atom_table(atom_table,wiggle_room=1.1,fractional=True,cell_vectors=None):
    """
    Uses distances in the atom_table to interpret bonding and construct an
    adjacency matrix

    Parameters
    ----------
    atom_table : pandas DataFrame
        Table with all of the information that is available about the atoms in the CIF 
        Shape is N_atoms x N_parameters-1 given in CIF 
    wiggle_room : float
        Parameter to adjust for looser or tighter bonds
    fractional : bool
        Whether the coordinates are fractional or not. Default is True
    cell_vectors : np.array
        The three Cartesian vectors representing the edges of the crystal cell. 
        Shape is (3,3). Must be provided if fractional==True. Default is none

    Returns
    -------
    adjacency_matrix : pandas DataFrame
        Adjacency matrix describing atom connectivity in the cif

    """
    # Make a matrix of pairwise distances
    if fractional == True:
        cart_coords = get_cartesian_coordinates(atom_table, cell_vectors)
    else:
        cart_coords = atom_table.loc[:,['_cartesian_x','_cartesian_y','_cartesian_z']].to_numpy()
    distances = distance_matrix(cart_coords, cart_coords)
    
    # Make a matrix of pairwise atomic radius sums
    radii_list = np.array([COVALENT_RADII[x] for x in atom_table.loc[:,'_atom_site_type_symbol'].tolist()])
    radii_sums = (radii_list.reshape(-1,1) + radii_list.reshape(1,-1)) * wiggle_room
    
    adjacency_matrix = pd.DataFrame(distances - radii_sums, index=atom_table.index, columns=atom_table.index)
    
    adjacency_matrix[adjacency_matrix>0] = 0
    adjacency_matrix[adjacency_matrix<0] = 1
    adjacency_matrix[distances==0] = 0
    
    return adjacency_matrix




def adjacency_matrix_from_atom_positions(atom_types, atom_positions, wiggle_room=1.1):
    """
    Takes a list of atom symbols and a separate list of their Cartesian coordinates and 
    calculates an adjacency matrix as a pandas DataFrame

    Parameters
    ----------
    atom_types : list
        List of the atom symbols in the structure
    atom_positions : list of np.arrays
        3D Cartesian coordinates of atoms in the atom_types list

    Returns
    -------
    adjacency_matrix : pandas DataFrame
        Adjacency matrix describing atom connectivity in the structure

    """
    distances = distance_matrix(atom_positions, atom_positions)
    # Make a matrix of pairwise atomic radius sums
    radii_list = np.array([COVALENT_RADII[x] for x in atom_types])
    radii_sums = (radii_list.reshape(-1,1) + radii_list.reshape(1,-1)) * wiggle_room
    
    adjacency_matrix = pd.DataFrame(distances - radii_sums)
    
    adjacency_matrix[adjacency_matrix>=0] = 0
    adjacency_matrix[adjacency_matrix<0] = 1
    adjacency_matrix[distances==0] = 0

    return adjacency_matrix


def molecular_graph_from_adjacency_matrix(adjacency_matrix):
    """
    Converts a pandas DataFrame adjacency matrix to a NetworkX graph object

    Parameters
    ----------
    adjacency_matrix : pandas DataFrame
        Adjacency matrix describing atom connectivity in the structure

    Returns
    -------
    graph : NetworkX Graph object
        NetworkX graph with all available attributes and methods. Note that atom 
        atom identities are not conserved in the node labeling since each node 
        needs a unique label for networkx
    
    """
    index = []
    for i in range(len(adjacency_matrix)):
        index.append(adjacency_matrix.index[i]+f'-{i}')
    adjacency_matrix.index=index
    adjacency_matrix.columns=index
    graph = nx.from_pandas_adjacency(adjacency_matrix)
    return graph



def readcif(path):
    """
    Reads in a cif file and interprets information about its structure

    Parameters
    ----------
    path : str
        The file path of the cif to be read.

    Returns
    -------
    filelines: list of str
        List of the lines from the CIF file
    cell_lengths : list  
        List of unit cell lengths
    cell_angles : list
        List of unit cell angles
    atom_table: pandas DataFrame
        Table with all of the information that is available about the atoms in the file
        Shape is N_atoms x N_parameters-1 given in CIF 
    adjacency_matrix: pandas DataFrame
        Adjacency matrix describing atom connectivity with the atom labels used in the
        file as indices. Shape is N_atoms x N_atoms

    """
    
    # Read in file
    with open(path , 'r', errors='ignore') as fi: # ignore takes care of unicode errors in some cif
        filelines = fi.readlines()
    
    # Remove leading and tailing whitespace
    for i,l in enumerate(filelines):
        filelines[i] = l.strip()
    
    # Find blocks with different types of information in the file
    looplines = []
    for i,l in enumerate(filelines):
        if l=='loop_':           
            looplines.append(i)
    
    bonding_info = None
    symmetry_info = None
    # Assign blocks of atom and bonding infomation about the structure
    for l in range(len(looplines)):
        next_break = len(filelines)
        # Work around for finding the end of the block with inconsistent formatting
        # Find the next line of only whitespace, assumed to indicate a switch to 
        # a different piece of structural information
        for k in range(looplines[l],len(filelines)):
            if not filelines[k].strip():
                next_break = k
                break
        
        # If the parsing is not at the last loop_ block, the end point is taken as
        # the min of the next whitespace line and the next loop_ block
        if l < len(looplines)-1:
            end = min(next_break, looplines[l+1])
        # If the parsing is at the last loop_ block, the end is just the end of the file
        else:
            end = min(next_break,len(filelines))
        if filelines[looplines[l]+1].startswith('_atom_site') and 'aniso' not in filelines[looplines[l]+1]:
            atom_info=filelines[looplines[l]+1:end]
        elif filelines[looplines[l]+1].startswith('_geom_bond_atom_'):
            bonding_info=filelines[looplines[l]+1:end]
        elif filelines[looplines[l]+1].startswith('_symmetry_equiv_pos') or filelines[looplines[l]+1].startswith('_space_group_symop'):
            symmetry_info=filelines[looplines[l]+1:end]
    
    cell_lengths=[0, 0, 0]
    cell_angles=[0, 0, 0]
    # Get the cell lattice information
    for line in filelines:
        if line.startswith("_cell_length_a"):
            temp = line.split()[1].replace(')','').replace('(','')
            cell_lengths[0] = float(temp)
        elif line.startswith("_cell_length_b"):
            temp = line.split()[1].replace(')','').replace('(','')
            cell_lengths[1] = float(temp)
        elif line.startswith("_cell_length_c"):
            temp = line.split()[1].replace(')','').replace('(','')
            cell_lengths[2] = float(temp)
        elif line.startswith("_cell_angle_alpha"):
            temp = line.split()[1].replace(')','').replace('(','')
            cell_angles[0] = float(temp)
        elif line.startswith("_cell_angle_beta"):
            temp = line.split()[1].replace(')','').replace('(','')
            cell_angles[1] = float(temp)
        elif line.startswith("_cell_angle_gamma"):
            temp = line.split()[1].replace(')','').replace('(','')
            cell_angles[2] = float(temp)
        elif "space_group_name" in line:
            space_group = " ".join(line.split()[1:])

    
    # Remove parentheses from atom_info lines 
    for i,line in enumerate(atom_info):
        atom_info[i]=line.replace("(","").replace(")","")      
  
    # Create table with atom information
    # Get the names of the atom information given (usually the same but may vary)
    columns=[]
    for l in atom_info:
        if l.startswith('_atom_'):
            columns.append(l)
    # Populate matrix with atom information by reading through the lines
    old_index = []
    atom_table = np.zeros((len(atom_info)-len(columns),len(columns)-1))
    atom_table = pd.DataFrame(atom_table).astype('object')
    for i in range(0,len(atom_info)-len(columns)):
        atom_props = atom_info[len(columns)+i].split()
        col_count = 0
        for j in range(0,len(atom_props)):
            if columns[j] != '_atom_site_label':
                try:
                    atom_table.iloc[i,col_count] = float(atom_props[j])
                except:
                    atom_table.iloc[i,col_count] = atom_props[j]
                col_count+=1
            else:
                old_index.append(atom_props[j])
    columns.remove('_atom_site_label')
    atom_table.columns=columns
    
    # Remake all atom labels to ensure that they are all unique
    label_index = []
    label_replace = {}
    for i,al in enumerate(old_index):
        atom_type = atom_table.loc[i,'_atom_site_type_symbol']           
        partition = atom_table.iloc[:i+1,:]
        n_atom_types = len(partition.loc[atom_table['_atom_site_type_symbol']==atom_type])
        new_label = atom_type+str(n_atom_types)
        label_index.append(new_label)
        label_replace[old_index[i]] = new_label
    atom_table.index = label_index
    # Update the old labels in the bonding_info section if it exists
    if bonding_info != None:
        for b in range(len(bonding_info)):
            info = bonding_info[b].split()
            if len(info) > 1:
                atom1 = info[0]
                atom2 = info[1]
                for old_label in list(label_replace.keys()):
                    if old_label == atom1:
                        info[0] = label_replace[old_label]
                    elif old_label == atom2:
                        info[1] = label_replace[old_label]
                    else:
                        continue
                bonding_info[b] = " ".join(info)
    
    # Remove any duplicate atoms that may be present from atom_table and bonding_info
    atom_table = remove_duplicate_atoms(atom_table)          
    if bonding_info != None:
        for b in range(len(bonding_info)-1,-1,-1):
           split=bonding_info[b].split()
           if len(split)>1:
               atom1 = split[0]
               atom2 = split[1]
               if any(i not in atom_table.index.tolist() for i in [atom1,atom2]):
                   bonding_info.pop(b)       
         
    # Create an adjacency matrix from the bonding_info if available. If not use
    # the helper function
    if bonding_info != None and len(bonding_info)>10:
        adjacency_matrix = np.zeros((len(atom_table),len(atom_table)))
        adjacency_matrix = pd.DataFrame(adjacency_matrix, index=atom_table.index, columns=atom_table.index)
        for i in range(len(bonding_info)):
           split=bonding_info[i].split()
           if len(split)>1:
               atom1 = split[0]
               atom2 = split[1]
               adjacency_matrix.loc[atom1,atom2]=1
               adjacency_matrix.loc[atom2,atom1]=1
        
    else:
        cell_vectors = calc_cell_vectors(cell_lengths, cell_angles)
        adjacency_matrix = adjacency_matrix_from_atom_table(atom_table, cell_vectors=cell_vectors) 
        
    # Break up the symmetry information into a list of str if it exists
    if symmetry_info != None:
        symmetry_elements = []
        for i in range(len(symmetry_info)):
            if all([x in symmetry_info[i] for x in ['x','y','z']]) and 'sym' not in symmetry_info[i]:
                symmetry_elements.append(symmetry_info[i].lstrip('0123456789'))
            else:
                continue
    else:
        symmetry_elements = []
    
    return filelines, cell_lengths, cell_angles, atom_table, adjacency_matrix, space_group, symmetry_elements


def readxyz_chargemol(filepath):
    """
    Reads in an xyz file in ChargeMol format and interprets information 
    about its structure.

    Parameters
    ----------
    filepath : str
        The file path of the cif to be read.

    Returns
    -------
    filelines: list of str
        List of the lines from the xyz file
    cell_lengths : list  
        List of unit cell lengths
    cell_angles : list
        List of unit cell angles
    atom_table: pandas DataFrame
        Table with all of the information that is available about the atoms in the file
        Shape is N_atoms x N_parameters-1 given in CIF 
    adjacency_matrix: pandas DataFrame
        Adjacency matrix describing atom connectivity with the atom labels used in the
        file as indices. Shape is N_atoms x N_atoms

    """
    # Read in file
    with open(filepath , 'r', errors='ignore') as fi: # ignore takes care of unicode errors in some cif
        filelines = fi.readlines()
    
    # Find the bounds of the first block that list atom positions and partial charges
    count = 0
    for i,line in enumerate(filelines):
        count+=1
        if line.isspace():
            break
    
    # Create atom_table to fill in
    section_1 = filelines[2:count-1]
    atom_table = np.zeros((len(section_1),5))
    atom_table = pd.DataFrame(atom_table).astype('object')
    atom_table.columns = ['_atom_site_type_symbol','_cartesian_x','_cartesian_y','_cartesian_z','_partial_charge']
    
    # Fill in atom_table
    for i,line in enumerate(section_1):
        line_info = line.split()
        atom_table.loc[i,'_atom_site_type_symbol'] = line_info[0]
        atom_table.loc[i,'_cartesian_x'] = float(line_info[1])
        atom_table.loc[i,'_cartesian_y'] = float(line_info[2])
        atom_table.loc[i,'_cartesian_z'] = float(line_info[3])
        atom_table.loc[i,'_partial_charge'] = float(line_info[4])
    atom_table.index = [str(x) for x in range(1,len(atom_table)+1)]
    
    # Get the cell vectors
    cell_vectors = np.zeros((3,3))
    cv_start_index = filelines[1].find('unitcell')
    cv_str = filelines[1][cv_start_index:].replace('[','').replace(']','').replace('{','').replace('}','').replace(',','').replace('unitcell','')
    
    cv_vals = cv_str.split()
    cell_vectors[0,:] = np.array([float(x) for x in cv_vals[0:3]])
    cell_vectors[1,:] = np.array([float(x) for x in cv_vals[3:6]])
    cell_vectors[2,:] = np.array([float(x) for x in cv_vals[6:]])
    
    adjacency_matrix = adjacency_matrix_from_atom_table(atom_table, cell_vectors=cell_vectors,fractional=False)
    
    return filelines, cell_vectors, atom_table, adjacency_matrix


def write_cif(filepath, cell_lengths, cell_angles, atom_table, adjacency_matrix, space_group='P1', symops=['x, y, z'], prepend_str=None):
    """
    Writes a CIF with from the provided information. Will save with P1 symmetry

    Parameters
    ----------
    filepath : str
        Path to where you want the CIF to be saved
    cell_lengths : list of float
        List of the a,b, and c crystal cell lengths
    cell_angles : list of float
        List of the alpha, beta, and gamma crystal cell angles
    atom_table : pandas DataFrame
        Table with all of the information that is available about the atoms in the file
        Shape is N_atoms x N_parameters-1 given in CIF 
    adjacency_matrix: pandas DataFrame
        Adjacency matrix describing atom connectivity with the atom labels used in the
        file as indices. Shape is N_atoms x N_atoms
    space_group : str
        Structure space group. Default is P1
    symops : list of str
        List of symmetry operations that exist in structure. Default is ['x, y, z']
    prepend_str : str
        String that will be prepended to the new file. May be helpful for retaining
        information from a source CIF. Default is None
    Returns
    -------
    None.

    """
    if prepend_str == None:
        file_str = "#============================\n" 
        file_str += "data_I\n"
    else:
        file_str = prepend_str
        
    name = os.path.basename(filepath).replace('.cif','')
    file_str+=f"_chemical_name_common     {name}\n"
    file_str+="\n"
    file_str+=f"{'_cell_length_a' : <25} {cell_lengths[0]}\n"
    file_str+=f"{'_cell_length_b' : <25} {cell_lengths[1]}\n"
    file_str+=f"{'_cell_length_c' : <25} {cell_lengths[2]}\n"
    file_str+=f"{'_cell_angle_alpha' : <25} {cell_angles[0]}\n"
    file_str+=f"{'_cell_angle_beta' : <25} {cell_angles[1]}\n"
    file_str+=f"{'_cell_angle_gamma' : <25} {cell_angles[2]}\n"
    file_str+="\n"

    file_str+=f"_space_group_name_H-M_alt      {space_group}\n"
    file_str+="_symmetry_Int_Tables_number     1\n\n"
    file_str+="loop_\n_space_group_symop_operation_xyz\n " 
    for s in symops:
        file_str += s+"\n"
    file_str+="\n"

    file_str+="loop_\n"
    file_str+="_atom_site_label\n"
    index = atom_table.index.tolist()
    props = atom_table.columns.tolist()
    for prop in props:
        file_str+=prop+"\n"
    for atom in index:
        file_str+=f"{atom : <10}"
        for prop in props:
            try:
                atom_prop = str(np.round(float(atom_table.loc[atom,prop]),6))
            except:
                atom_prop = str(atom_table.loc[atom,prop])
            file_str += f"{atom_prop : <12}"
        file_str+="\n"
    
    file_str+="\n"
    file_str+="loop_\n"
    file_str+="_geom_bond_atom_site_label_1\n"
    file_str+="_geom_bond_atom_site_label_2\n"
    file_str+="_geom_bond_site_symmetry_1\n"
    file_str+="_geom_bond_site_symmetry_2\n"
    mask = (adjacency_matrix == 1)
    stack = mask.stack()
    bonds = stack[stack]
    for atom1,atom2 in bonds.index:
        if f"{atom2 : <10}{atom1 : <10}  1_555  1_555\n" not in file_str:
            file_str+=f"{atom1 : <10}{atom2 : <10}  1_555  1_555\n"
    file_str+="\n\n#END"
    
    with open(filepath, 'w') as f:
        f.write(file_str)


def read_substructure_xyz(filepath, read_H=False):
    """
    Reads xyz files (assumes Cartesian coordinates). Returns a dict indexed by atom number.
    Only for reading xyz files of predefined substructures. H atoms not included in dict
    
    Parameters
    ----------
    filepath : str
        Filepath to the xyz file to be read
    read_H : bool
        Whether to read H atoms into the substructure or not. Default is False
    Returns
    -------
    atoms : dict
        Dict keys are sequential atom numbers as they appear in the file. Each dict value
        is a list. The first element in the list is the atom identity. The second 
        element is a tuple of the atom coordinates

    """
    with open (filepath, 'r') as f:
        filelines = f.readlines()

    atoms={}
    for i in range(2,len(filelines)):
        split = filelines[i].split()
        if read_H==False:
            if split[0] != 'H':
                coords = []
                for j in range(1,len(split)):
                    coords.append(float(split[j]))
                atoms[len(atoms.keys())] = [split[0],tuple(coords)]
        else:
            coords = []
            for j in range(1,len(split)):
                coords.append(float(split[j]))
            atoms[len(atoms.keys())] = [split[0],tuple(coords)]

    return atoms


### Old version, WAY SLOWER and uses too much memory for a laptop for anything larger than a couple dozen atoms
# def find_substructures(atom_table, cell_vectors, substructure_type='mof_linker_body', include_H=False, to_find=None, 
#                        adjacency_matrix=None, use_distance=True, wiggle_room=0.1):
#     """
#     Searches the main structure for pre-specified substructures that may have rotational freedom
#     that causes disorder. Reads xyz files of the pre-specified substructures and iterates over combinations
#     of atoms in the main structure, looking for combinations with the same atom types and interatomic 
#     distances (within an avg fractional deviation of wiggle_room) as a bond in the substructure. 

#     Parameters
#     ----------
#     atom_table : pandas DataFrame
#         Table with all of the information that is available about the atoms in the file
#         Shape is N_atoms x N_parameters-1 given in CIF 
#     cell_vectors : np.array
#         The three Cartesian vectors representing the edges of the crystal cell. 
#         Shape is (3,3)
#     substructure_type : str
#         Which type of substructure to search for. Default is 'mof_linker_body'. Other options are
#         'mof_linker_functional_group', 'solvent' and 'gas'
#     include_H : bool
#         Whether to include H atoms in the substructure search. Default is False
#     to_find : list
#         List of specific substructures to search for. Default is None and all available
#         pre-defined substructures will be identified
#     adjacency_matrix : pandas DataFrame
#         Adjacency matrix describing atom connectivity in the structure. If available, will be used to construct
#         mini adjacency matrices with possible substructure atoms. Default value is None
#     use_distance : bool
#         Whether to compare iteratomic distances when seeing if a potential substructure is a match.
#         Setting to False will make the function only look at adjacency matrices to decide if a 
#         match is found. That's fine for most but can make distinguishing conformers hard/impossible.
#         If False, wiggle_room is set to 10**6 to make the comparison meaningless. Default is True
#     wiggle_room : float
#         Acceptable average fractional deviation in interatomic distances for distinguishing conformers.
#         A smaller number here will make the matching criterion more stringent.
#     Returns
#     -------
#     cif_substructures : dict
#         Dictionary with all of substructures that are found in the main structure, numerically indexed.
#         Each entry in the dict corresponds to a subdict that gives the substructure type (i.e., benzene
#         carboxylate, etc.) and the labels of the atoms in the substructure.
#     """
#     # Read in substructure files to search for
#     substructures = {}
#     available_substructures = os.listdir(file_dir+f'/../materials/substructures/{substructure_type}/')
#     available_substructures = [x.replace('.xyz','') for x in available_substructures]
#     available_substructures.sort()
#     if to_find == None:
#         # Read in substructures
#         for substructure in os.listdir(file_dir+f'/../materials/substructures/{substructure_type}/'):
#             if 'xyz' in substructure:
#                 substructures[substructure.replace('.xyz','')] = read_substructure_xyz(file_dir+f'/../materials/substructures/{substructure_type}/'+substructure, read_H=include_H)
#     else:
#         for substructure in to_find:
#             if substructure in available_substructures :
#                 substructures[substructure] = read_substructure_xyz(file_dir+f'/../materials/substructures/{substructure_type}/'+substructure+'.xyz', read_H=include_H)
#             else:
#                 print(f"{substructure} is not valid query. Please either add the substructure to the library or try a different name. The valid options are:\n{available_substructures}")
    
#     # Get the atom types and interatomic distances in the 
#     # substructure relative to whatever the first atom is
#     substructure_data = {}
#     for func_group in list(substructures.keys()):       
#         func_group_atom_types = [substructures[func_group][i][0] for i in list(substructures[func_group].keys())]
#         func_group_coords = np.array([substructures[func_group][func_group_atom][1] for func_group_atom in list(substructures[func_group].keys())])               
#         func_group_distance_matrix = distance_matrix(func_group_coords, func_group_coords)
#         func_group_adjacency_matrix = adjacency_matrix_from_atom_positions(np.array(func_group_atom_types), np.array(func_group_coords))
        
#         substructure_data[func_group] = {'types': func_group_atom_types,
#                                           'starting_atom_distances': np.unique(func_group_distance_matrix[0,:]),
#                                           'distance_matrix': np.round(pd.DataFrame(func_group_distance_matrix, index=func_group_atom_types, columns=func_group_atom_types),1),
#                                           'adjacency_matrix': func_group_adjacency_matrix}

    
#     # Make a matrix of pairwise distances in the main CIF
#     cart_coords = get_cartesian_coordinates(atom_table, cell_vectors)
#     cif_distances = distance_matrix(cart_coords, cart_coords)
#     cif_distances = pd.DataFrame(cif_distances, index=atom_table.index, columns=atom_table.index)
    
    
#     # Find potential matching substructures in the main CIF
#     cif_substructures = {}
#     index = atom_table.index.tolist()
#     # Redundancy checks to keep the same combinations of atoms from being evaluated repeatedly
#     redundancy_check1 = []
#     redundancy_check2 =[]  
#     # Iterate over each atom in the main CIF
#     for i, a1 in enumerate(index):   
#     # Iterate over each predefined functional group
#         for func_group in list(substructures.keys()): 
#         # if func_group == 'carboxylate':   Makes testing different functional groups faster during development     
#             # Get the arbitrary starting atom of the substructure
#             starting_atom_type = substructure_data[func_group]['types'][0]
#             # Get the types of the other atoms
#             other_func_group_atoms = substructure_data[func_group]['types'][1:]       
#             possible_substr_atoms = [a1]
#             # Check if the atom is the same type as the substructure
#             # starting atom 
#             if atom_table.loc[a1,'_atom_site_type_symbol'] == starting_atom_type :                    
#                 # Get all atoms that are the right type and distance from the starting atom and could
#                 # potentially be part of the substructure
#                 for a2 in index:
#                     for n,k in enumerate(other_func_group_atoms):
#                         if (
#                             k == atom_table.loc[a2,'_atom_site_type_symbol'] 
#                             and abs(substructure_data[func_group]['starting_atom_distances'][n+1] - cif_distances.loc[a1,a2]) < 0.5
#                             and a2 not in possible_substr_atoms
#                             ):
#                             possible_substr_atoms.append(a2)

#             # If enough atoms of the right type are found and this particular
#             # list of atoms has not already been evaluated, evaluate further.
#             if (
#                 len(possible_substr_atoms) >= len(substructure_data[func_group]['types'])
#                 and sorted(possible_substr_atoms) not in redundancy_check1 
#                     ): 
#                 # Create a list of all permutations that are the same length as the substructure and start with atom a1. 
#                 permutations = list(itertools.permutations(possible_substr_atoms[1:], r=len(substructure_data[func_group]['types'])-1))
#                 for p in permutations:
#                     p = list(p)
#                     p.insert(0,possible_substr_atoms[0])
#                     atom_data = atom_table.loc[p,:]
#                     atom_type_list = atom_data.loc[:,'_atom_site_type_symbol']
#                     # If the ordering of the atom types is the same as in the substructure, create adjacency and distance matrices
#                     if atom_type_list.tolist() == substructure_data[func_group]['types']:
#                         if adjacency_matrix is None:
#                             possible_substr_adjacency_matrix = adjacency_matrix_from_atom_table(atom_data, cell_vectors=cell_vectors)
#                         else:
#                             possible_substr_adjacency_matrix = adjacency_matrix.loc[p,p]
#                         adjacency_matrix_difference = np.sum(np.sum(np.abs(np.subtract(possible_substr_adjacency_matrix.to_numpy(), substructure_data[func_group]['adjacency_matrix'].to_numpy())),axis=0))
#                         possible_substr_coords = get_cartesian_coordinates(atom_table.loc[p,:], cell_vectors)
#                         possible_substr_distance_matrix = distance_matrix(possible_substr_coords, possible_substr_coords)
#                         avg_distance_dev = np.mean(np.divide(np.abs(np.subtract(possible_substr_distance_matrix, substructure_data[func_group]['distance_matrix'])),np.array(substructure_data[func_group]['distance_matrix'])))
#                         # Make the distance comparison meaningless by setting wiggle_room really high if distances are not used as a 
#                         # matching criterion
#                         if use_distance == False:
#                             wiggle_room = 10**6
#                         # If the adjacency matrices match and the distances are rougly equal, log as a substructure. The distance check is nominally covered by
#                         # the adjacency matrix but can help prevent conformers or psuedo conformers from being mislabeled like a cyclohexane 
#                         # being mistaken for a benzene etc.
#                         if (
#                             adjacency_matrix_difference == 0
#                             and avg_distance_dev <= wiggle_room
#                             and sorted(p) not in redundancy_check2
#                             ):
#                             # Calculate center of mass of the substructure
#                             masses = [MASS[atom_table.loc[x,'_atom_site_type_symbol']] for x in p]
#                             c_o_m = geometry.center_of_mass(masses, possible_substr_coords)
#                             # Add information to the substructure dict
#                             cif_substructures[len(cif_substructures.keys())]= {'type': func_group,
#                                                                           'atom_labels': p,
#                                                                           'coords': possible_substr_coords,
#                                                                           'center_of_mass': c_o_m
#                                                                           }
#                             redundancy_check2.append(sorted(p))
#                             break
#                         else:
#                             continue
                                            
#                 redundancy_check1.append(sorted(possible_substr_atoms))

#     return cif_substructures


def find_substructures(atom_table, cell_vectors, substructure_type='mof_linker_body', include_H=False, to_find=None, 
                       adjacency_matrix=None):
    """
    Searches the main structure for pre-specified substructures that may have rotational freedom
    that causes disorder. Reads xyz files of the pre-specified substructures and iterates over combinations
    of atoms in the main structure, looking for combinations with the same atom types and interatomic 
    distances (within an avg fractional deviation of wiggle_room) as a bond in the substructure. 

    Parameters
    ----------
    atom_table : pandas DataFrame
        Table with all of the information that is available about the atoms in the file
        Shape is N_atoms x N_parameters-1 given in CIF 
    cell_vectors : np.array
        The three Cartesian vectors representing the edges of the crystal cell. 
        Shape is (3,3)
    substructure_type : str
        Which type of substructure to search for. Default is 'mof_linker_body'. Other options are
        'mof_linker_functional_group', 'solvent' and 'gas'
    include_H : bool
        Whether to include H atoms in the substructure search. Default is False
    to_find : list
        List of specific substructures to search for. Default is None and all available
        pre-defined substructures will be identified
    adjacency_matrix : pandas DataFrame
        Adjacency matrix describing atom connectivity in the structure. If available, will be used to construct
        mini adjacency matrices with possible substructure atoms. Default value is None

    Returns
    -------
    cif_substructures : dict
        Dictionary with all of substructures that are found in the main structure, numerically indexed.
        Each entry in the dict corresponds to a subdict that gives the substructure type (i.e., benzene
        carboxylate, etc.) and the labels of the atoms in the substructure.
    """
    # Read in substructure files to search for
    substructures = {}
    available_substructures = os.listdir(file_dir+f'/../materials/substructures/{substructure_type}/')
    available_substructures = [x.replace('.xyz','') for x in available_substructures]
    available_substructures.sort()
    if to_find == None:
        # Read in substructures
        for substructure in os.listdir(file_dir+f'/../materials/substructures/{substructure_type}/'):
            if 'xyz' in substructure:
                substructures[substructure.replace('.xyz','')] = read_substructure_xyz(file_dir+f'/../materials/substructures/{substructure_type}/'+substructure, read_H=include_H)
    else:
        for substructure in to_find:
            if substructure in available_substructures :
                substructures[substructure] = read_substructure_xyz(file_dir+f'/../materials/substructures/{substructure_type}/'+substructure+'.xyz', read_H=include_H)
            else:
                print(f"{substructure} is not valid query. Please either add the substructure to the library or try a different name. The valid options are:\n{available_substructures}")
    
    # Get the atom types and interatomic distances in the 
    # substructure relative to whatever the first atom is
    substructure_data = {}
    for func_group in list(substructures.keys()):       
        func_group_atom_types = [substructures[func_group][i][0] for i in list(substructures[func_group].keys())]
        func_group_coords = np.array([substructures[func_group][func_group_atom][1] for func_group_atom in list(substructures[func_group].keys())])               
        func_group_adjacency_matrix = adjacency_matrix_from_atom_positions(np.array(func_group_atom_types), np.array(func_group_coords))
        
        substructure_data[func_group] = {'types': func_group_atom_types,
                                          'adjacency_matrix': func_group_adjacency_matrix}

    
    # Convert substructures to NetworkX graphs
    substructure_graphs = {}
    for sub in list(substructure_data.keys()):
        G = nx.from_pandas_adjacency(substructure_data[sub]['adjacency_matrix'])
        types = substructure_data[sub]['types']
        for node, atom_type in zip(G.nodes, types):
            G.nodes[node]["atom_type"] = atom_type
        substructure_graphs[sub] = G        

    if adjacency_matrix is None:
        adjacency_matrix = adjacency_matrix_from_atom_table(atom_table,cell_vectors=cell_vectors)

    # Convert main structure to networkx graph
    G = nx.from_pandas_adjacency(adjacency_matrix)
    types = list(atom_table.loc[:, '_atom_site_type_symbol'])
    labels = atom_table.index.tolist()
    for node, atom_type, label in zip(G.nodes, types, labels):
        G.nodes[node]["atom_type"] = atom_type
        G.nodes[node]["atom_label"] = label
            
    # Subgraph search
    cif_substructures = {}
    for sub, subG in substructure_graphs.items():
        matcher = nx.isomorphism.GraphMatcher(
            G, subG,
            node_match=nx.isomorphism.categorical_node_match("atom_type", None)
        )
        if matcher.subgraph_is_isomorphic():
            seen = set()  # store frozensets of linker atoms
        
            for mapping in matcher.subgraph_isomorphisms_iter():
                sub_atoms = list(G.nodes[n]["atom_label"] for n in mapping.keys())
        
                # Deduplicate based on the *set* of linker atoms
                key = frozenset(sub_atoms)
                if key not in seen:
                    seen.add(key)
                    # Add any bonded H atoms that were not included in structure search
                    # to the substructure
                    for atom in sub_atoms:
                        bonded_atoms = adjacency_matrix.loc[adjacency_matrix[atom]==1].index.tolist()
                        for b in bonded_atoms:
                            if atom_table.loc[b,'_atom_site_type_symbol'] == 'H' and b not in sub_atoms:
                                sub_atoms.append(b)
                    cif_substructures[len(cif_substructures.keys())] = (sub, sub_atoms)

    return cif_substructures



def identify_connected_components(adjacency_matrix):
    """
    Takes in adjacency matrix and returns connected components in the cif. Useful
    to identify guests or other non-bonded components in the structure

    Parameters
    ----------
    adjacency_matrix : pandas DataFrame
        Adjacency matrix describing atom connectivity in the structure.

    Returns
    -------
    components_dict : dict
        Dict of the connected components in the structure. Keys are sequential numbers.
        Values are tuples where the first element is  the number of atoms and the 
        second element is a list of the atom labels in that component.

    """
    # Find the number of connected components in the structure
    graph = sparse.csr_array(adjacency_matrix.to_numpy())
    n_components, component_labels = sparse.csgraph.connected_components(csgraph=graph, directed=False, return_labels=True)
    
    # Create a dict where the keys are component labels and values are a list of the 
    # atom labels in that component
    components_dict = {}
    for i in range(n_components):
        atom_labels = []
        for j in range(len(component_labels)):
            if component_labels[j] == i:
                atom_labels.append(adjacency_matrix.index[j])
        components_dict[i] = (len(atom_labels),atom_labels)

    return components_dict
    

    
def get_primitive(data_path, write_path, occupancy_tolerance=10**6):
    """
    Calculates and writes the primitive cell of the provided structure. Should
    only be used on cleaned CIFs.

    Parameters
    ----------
    data_path : str
        The path to the CIF for which the primitive cell will be calculated.
    write_path : str
        The path to where the cif of the primitive cell will be written.
    occupancy_tolerance : float
        Scales down occupancies for a site to one, if they sum to below occupancy_tolerance.

    Returns
    -------
    None

    """
    s = CifParser(data_path, occupancy_tolerance=occupancy_tolerance)
    sprim = s.parse_structures(primitive=True)[0]
    sprim.to(write_path)  


def atom_table_from_xyz(filepath):
    """
    Creates an atom table from a standard format .xyz file of a molecule

    Parameters
    ----------
    filepath : str
        Path to xyz file

    Returns
    -------
    atom_table : pd.DataFrame
        Basic atom table with atomic species and spatial information

    """

    with open(filepath,'r') as f:
        filelines = f.readlines()
    
    atom_types = []
    x_coords = []
    y_coords = []
    z_coords = []
    for line in filelines[2:]:
        atom_info = line.split()
        atom_types.append(atom_info[0])
        x_coords.append(atom_info[1])
        y_coords.append(atom_info[2])
        z_coords.append(atom_info[3])
    
    atom_table = pd.concat([pd.Series(atom_types),pd.Series(x_coords),pd.Series(y_coords),pd.Series(z_coords)],axis=1,ignore_index=True)
    atom_table.columns = ['_atom_site_type_symbol','_cartesian_x','_cartesian_y','_cartesian_z']
    return atom_table


def pymatgen_to_fl(pmgs):
    """
    Converts a pymatgen Structure to a first_light Structure
    
    Parameters
    ----------
    pmgs : pymatgen Structure object
        pymatgen Structure to be converted to first_light Structure
    
    Returns
    -------
    fls : first_light Structure object

    """
    from first_light.classes.Structure import Structure
    fls = Structure()
    fls.pmgs = pmgs
    fls.cell_lengths = pmgs.lattice.abc
    fls.cell_angles = pmgs.lattice.angles
    fls.cell_vectors = calc_cell_vectors(fls.cell_lengths, fls.cell_angles)
    fls.natoms = len(pmgs.species)
    species = pmgs.species
    atoms = []
    mass = 0
    for i in range(len(pmgs.species)):
        a_type = species[i].symbol
        a_coords = pmgs.frac_coords[i]
        mass += MASS[a_type]
        atoms.append(Atom(Sym=a_type,xyz=a_coords))
    fls.atoms = atoms   
    fls.mass = mass
    atom_table = fls.make_atom_table()
    fls.graph = adjacency_matrix_from_atom_table(atom_table, cell_vectors=fls.cell_vectors)

    return fls

def find_and_remove_overlap(atom_table, adjacency_matrix, cell_vectors):
    """
    Removes overlapping atoms. Atoms are assumed to be overlapping if the distance
    between them is less than minimum covalent radius between the two

    Parameters
    ----------
    atom_table : pandas DataFrame
        Table with all of the information that is available about the atoms in the file
        Shape is N_atoms x N_parameters-1 given in CIF (first parameter is always
        and atom label and is used for indices in dataframe, usually 4 other params)
    adjacency_matrix: pandas DataFrame
        Adjacency matrix describing atom connectivity with the atom labels used in the
        file as indices. Shape is N_atoms x N_atoms
    cell_vectors : np.array
        The three Cartesian vectors representing the edges of the crystal cell. 
        Shape is (3,3).

    Returns
    -------
    atom_table : pandas DataFrame
        Updated atom_table with overlapping atoms removed
    adjacency_matrix: pandas DataFrame
        Updated adjacency matrix with any bonds involving overlapping atoms removed

    """

    # Make a matrix of pairwise distances
    cart_coords = get_cartesian_coordinates(atom_table, cell_vectors)
    distances = distance_matrix(cart_coords, cart_coords)
    distances = pd.DataFrame(distances, index=atom_table.index, columns=atom_table.index)
    
    # Make a matrix of minimum allowable distances. 1.6 multiplier found to catch 
    # most cases without removing atoms that aren't 
    radii = np.array([COVALENT_RADII[x] for x in atom_table.loc[:,'_atom_site_type_symbol'].tolist()])
    min_distances = pd.DataFrame(np.minimum(radii[:, None], radii[None, :])*1.4,index=atom_table.index, columns=atom_table.index)
    
    # Find instances where the interatomic distance is less than the minimum
    diffs = distances.subtract(min_distances)
    mask = (diffs < 0) & (~np.eye(len(diffs), dtype=bool))
    overlapping_atoms = mask.stack()[lambda x: x].index
    
    # Drop the overlapping atom with the higher index from each pair
    if len(overlapping_atoms) >= 2:
        for i in range(len(overlapping_atoms)):
            atom_table = atom_table.drop(overlapping_atoms[i][1])
            adjacency_matrix = adjacency_matrix.drop(overlapping_atoms[i][1])
            adjacency_matrix = adjacency_matrix.drop(overlapping_atoms[i][1], axis=1)
    # For edge case where there is only one pair of overlapping atoms and the 
    # shape of overlapping atoms is (2,)
    elif len(overlapping_atoms == 1):
        atom_table = atom_table.drop(overlapping_atoms[1])
        adjacency_matrix = adjacency_matrix.drop(overlapping_atoms[1])
        adjacency_matrix = adjacency_matrix.drop(overlapping_atoms[1], axis=1)
    # If no overlap return the unaltered atom_table and adjacency_matrix
    elif len(overlapping_atoms == 0):
        return atom_table, adjacency_matrix
    
    return atom_table, adjacency_matrix


def remove_disordered_substructures (cif_substructures, atom_table, adjacency_matrix):
    """
    Goes through the pre-defined substructures used in find_substructures and looks for overlap
    (as indicated by center of mass that is <1A apart). Deletes one pair of the disordered atoms

    Parameters
    ----------
    cif_substructures : dict
        Dictionary with all of substructures that are found in the main structure, numerically indexed.
        Each entry in the dict corresponds to a subdict that gives the substructure type (i.e., benzene
        carboxylate, etc.) and the labels of the atoms in the substructure.
    atom_table : pandas DataFrame
        Table with all of the information that is available about the atoms in the file
        Shape is N_atoms x N_parameters-1 given in CIF (first parameter is always
        an atom label and is used for indices in dataframe, usually 4 other params)
    adjacency_matrix: pandas DataFrame
        Adjacency matrix describing atom connectivity with the atom labels used in the
        file as indices. Shape is N_atoms x N_atoms

    Returns
    -------
    atom_table : pandas DataFrame
        Updated atom_table with disordered atoms removed
    adjacency_matrix: pandas DataFrame
        Updated adjacency matrix with any bonds involving disordered atoms removed

    """

    # Iterate over substructure combinations to see if any have centers of mass
    # that are within 1 A of each other and are the same type of substructure
    overlapping_substructures = []
    for i in range(len(cif_substructures.keys())):
        for j in range(len(cif_substructures.keys())):
            distance = geometry.distance(cif_substructures[i]['center_of_mass'],cif_substructures[j]['center_of_mass'])
            if (
                distance <= 1 and 
                i!=j and 
                sorted((i,j)) not in overlapping_substructures and
                cif_substructures[i]['type'] == cif_substructures[j]['type']
                ):
                overlapping_substructures.append(sorted((i,j)))
    
    
    # For each overlap pair, find the common atoms and delete one set of the atoms in dispute
    for pair in overlapping_substructures:
        s1 = cif_substructures[pair[0]]
        s2 = cif_substructures[pair[1]]
        
        s1_atoms = s1['atom_labels']
        s2_atoms = s2['atom_labels']
        
        for s2a in s2_atoms:
            if s2a in s1_atoms:
                continue
            else:
                try:
                    atom_table = atom_table.drop(s2a, axis=0)
                    adjacency_matrix = adjacency_matrix.drop(s2a, axis=0)
                    adjacency_matrix = adjacency_matrix.drop(s2a, axis=1)
                except:
                    continue
                
    return atom_table, adjacency_matrix


def add_remove_substructure_to_library(a_or_r,substructure_type,xyzpath=None):
    """
    Allows user to add or remove possibly disordered substructures to search for 

    Parameters
    ----------
    a_or_r : str
        Whether to add or remove a given substructure. Possible values are 'add'
        and 'remove'
    substructure_type : str
        Which type of substructure to add/remove. Default is 'mof_linker_body'. Other options are
        'mof_linker_functional_group', 'solvent' and 'gas'
    xyzpath : str
        File path to an xyz file of the desired substructure. Note that the atomic
        configuration should be relaxed with MD prior to adding to the substructure
        library.

    Returns
    -------
    None.

    """
    if a_or_r == 'add':
        try:
            subprocess.Popen(f"cp {xyzpath} {file_dir}/../materials/substructures/{substructure_type}/",shell=True)
        except:
            print('Please provide a valid path to a substructure xyz file')
    
    elif a_or_r == 'remove':
        available_substructures = os.listdir(file_dir+'/../materials/substructures/{substructure_type}/')
        input_list = list(input(f'Please list which substructures you would like to remove from the following list, separated by commas:\n{available_substructures}\n'))
        to_remove = []
        substr = ""
        for i, c in enumerate(input_list):
            if c != ',':
                substr+=c
            elif c == ',':
                to_remove.append(substr)
                substr=""
            if i == len(input_list)-1:
                to_remove.append(substr)
        to_remove = [x.strip() for x in to_remove]
        if len(to_remove)==1:
            subprocess.Popen(f'rm {file_dir}/../materials/substructures/{to_remove[0]}',shell=True)
        else:
            for substr in to_remove:
                subprocess.Popen(f'rm {file_dir}/../materials/substructures/{substr}',shell=True)   
    else:
        print("Please indicate whether to 'add' or 'remove' the substructure as the function argument.")


def delete_nonbound_atoms(atom_table, adjacency_matrix, delete_metals=False):
    """
    Removes any atoms that are not connected to the main molecular structure, defined as the
    graph with the most connected components. Any guests that contain metal atoms
    can be removed but are excluded by default since they are usually important for stability 
    and/or adsorption.

    Parameters
    ----------
    atom_table : pandas DataFrame
        Table with all of the information that is available about the atoms in the file
        Shape is N_atoms x N_parameters-1 given in CIF (first parameter is always
        an atom label and is used for indices in dataframe, usually 4 other params)
    adjacency_matrix: pandas DataFrame
        Adjacency matrix describing atom connectivity with the atom labels used in the
        file as indices. Shape is N_atoms x N_atoms
    delete_metals : bool
        Whether to remove minor species that contain metal atoms. Default is False.

    Returns
    -------
    atom_table : pandas DataFrame
        Updated atom_table with unbound atoms/guests removed
    adjacency_matrix: pandas DataFrame
        Updated adjacency matrix with unbound atoms/guests removed

    """
    components_dict = identify_connected_components(adjacency_matrix)
    
    # Find the largest fragment, assumed to be the main body of the structure
    largest_fragment = 0
    for fragment in list(components_dict.keys()):
        if components_dict[fragment][0] > largest_fragment:
            largest_fragment = components_dict[fragment][0]
            largest_fragment_id = fragment
    store = []
    # For all fragments besides the largest, check if a metal is included
    for fragment in list(components_dict.keys()):
        if fragment != largest_fragment_id:
            atom_types = []
            for atom in components_dict[fragment][1]:
                atom_types.append(atom_table.loc[str(atom),'_atom_site_type_symbol'])
        
            if any([x in METALS_SYM for x in atom_types]) or any([x == 'B' for x in atom_types]):
                if delete_metals == False:
                    continue
                else:
                    atom_table = remove_atoms(components_dict[fragment][1], atom_table)
                    adjacency_matrix = adjacency_matrix.loc[atom_table.index,atom_table.index]
                    store.append(components_dict[fragment][1])
            else:
                atom_table = remove_atoms(components_dict[fragment][1], atom_table)
                adjacency_matrix = adjacency_matrix.loc[atom_table.index,atom_table.index]        
                store.append(components_dict[fragment][1])

    return atom_table, adjacency_matrix, store



def remove_bound_molecules(atom_table, cell_vectors, adjacency_matrix, guest_type='solvent'):
    """
    Removes bound pre-defined guest molecules from the structure. Works basically the same 
    as disorder removal by search for the bound molecule as a substructure.

    Parameters
    ----------
    atom_table : pandas DataFrame
        Table with all of the information that is available about the atoms in the file
        Shape is N_atoms x N_parameters-1 given in CIF (first parameter is always
        an atom label and is used for indices in dataframe, usually 4 other params)
    adjacency_matrix: pandas DataFrame
        Adjacency matrix describing atom connectivity with the atom labels used in the
        file as indices. Shape is N_atoms x N_atoms
    substructure_type : str
        Which type of guest to search for. Default is 'solvent'. Other option is 'gas'

    Returns
    -------
    atom_table : pandas DataFrame
        Updated atom_table with bound atoms/guests removed
    adjacency_matrix: pandas DataFrame
        Updated adjacency matrix with bound atoms/guests removed

    """
    guests = find_substructures(atom_table, cell_vectors, substructure_type=guest_type, include_H=True, adjacency_matrix=adjacency_matrix)
    for g in list(guests.keys()):
        atom_table = atom_table.drop(guests[g]['atom_labels'])
    adjacency_matrix = adjacency_matrix.loc[atom_table.index,atom_table.index]
    return atom_table, adjacency_matrix


def clean_mof_cif (cifpath, savepath, substructures=None, remove_bound_guests=True):
    """
    Combines all the cleaning functions to return a cleaned version of the
    input MOF cif. Will remove overlapping atoms, disordered molecular substructures,
    and unbound guest molecules

    Parameters
    ----------
    cifpath : str
        File path of target cif to be cleaned
    savepath : str
        File path of where to save cleaned cif
    substructures : list
        List of specific substructures to search for. Default is None and all available
        pre-defined substructures will be identified
    remove_bound_guests : bool
        Whether or not to remove covalently bound guest molecules such as solvents. The default is True.

    Returns
    -------
    None.

    """
    # Read in cif information from file
    cif_info = readcif(cifpath)  
    cell_lengths = cif_info[1]
    cell_angles = cif_info[2]
    atom_table = cif_info[3]
    adjacency_matrix = cif_info[4]
    
    # Find and remove disordered 'body' substructures in the cif
    cell_vectors = calc_cell_vectors(cell_lengths, cell_angles)
    print(f"Identifying pre-defined MOF linker substructures from {os.path.basename(cifpath)}", flush=True)
    mb_substructures = find_substructures(atom_table, cell_vectors, to_find=substructures, adjacency_matrix=adjacency_matrix)
    print("Removing disordered/overlapping substructures", flush=True)
    clean_atom_table, clean_adjacency_matrix = remove_disordered_substructures(mb_substructures, atom_table, adjacency_matrix)
    
    # Find and remove disordered 'functional group' substructures in the cif
    cell_vectors = calc_cell_vectors(cell_lengths, cell_angles)
    print(f"Identifying pre-defined MOF linker functional groups from {os.path.basename(cifpath)}", flush=True)
    mf_substructures = find_substructures(atom_table, cell_vectors, to_find=substructures, 
                    adjacency_matrix=adjacency_matrix, substructure_type='mof_linker_functional_group', include_H=True)
    print("Removing disordered/overlapping functional groups", flush=True)
    clean_atom_table, clean_adjacency_matrix = remove_disordered_substructures(mf_substructures, atom_table, adjacency_matrix)
    
    if remove_bound_guests == True:
        print("Removing bound guests species", flush=True)
        clean_atom_table, clean_adjacency_matrix = remove_bound_molecules(clean_atom_table, cell_vectors, clean_adjacency_matrix)

    # Remove unbound guests molecules and atoms remaining from disorder removal
    print("Removing unbound guests species", flush=True)
    clean_atom_table, clean_adjacency_matrix = delete_nonbound_atoms(clean_atom_table, clean_adjacency_matrix)
    
    # Write the new cif to a new file
    write_cif(savepath, cell_lengths, cell_angles, clean_atom_table, clean_adjacency_matrix)
    print(f"Finished cleaning {os.path.basename(cifpath)}", flush=True)


def clean_mof_xyz_chargemol(filepath,savepath):
    """
    OpenDAC xyz files sometimes have unbound fragments in the file (probably artifact of
    conversion from a CoREMOF cif to xyz). Function returns a cleaned version of the 
    ChargeMol format xyz with unbound atoms/structures removed. It's assumed that there is
    no disorder to clean since the structures are originally from CoREMOF. The only
    change to the file is to remove atoms associated with fragments and update the indexing.
    
    Parameters
    ----------
    filepath : str
        File path of target xyz to be cleaned
    savepath : str
        File path of where to save cleaned xyz

    Returns
    -------
    None.

    """
    # Read in cif information from file
    xyz_info = readxyz_chargemol(filepath) 
    filelines = xyz_info[0]
    atom_table = xyz_info[2]
    adjacency_matrix = xyz_info[3]
    
    # Remove free floating atoms
    clean_atom_table, clean_adjacency_matrix = delete_nonbound_atoms(atom_table, adjacency_matrix)
    
    # Find the lines associated with the first block of info
    start1 = 2
    end1 = 0
    for i,line in enumerate(filelines):
        if line.isspace():
            end1 = i
            break
    section_1 = filelines[start1:end1]
    
    # Find lines associated with second block of info
    start2 = 0
    end2 = 0
    for i,line in enumerate(filelines):
        if 'three eigenvalues of traceless quadrupole moment tensor' in line:
            start2 = i+1
        if start2!=0 and line.isspace():
            end2 = i
            break
    section_2 = filelines[start2:end2]
  
    # Find lines associated with third block of info
    start3 = 0
    end3 = 0
    for i,line in enumerate(filelines):
        if 'Rsquared where a and b are in atomic units and Rsquared is the squared correlation coefficient' in line:
            start3 = i+1
        if start3!=0 and line.isspace():
            end3 = i
            break
    section_3 = filelines[start3:end3]
    
    # Remove lines associated with deleted atoms from each section
    index = [int(x) for x in clean_atom_table.index.values.tolist()]
    new_section_1 = [section_1[i-1] for i in index]
    new_section_2 = [section_2[i-1] for i in index]
    new_section_3 = [section_3[i-1] for i in index]
    
    # Update indeces in sections 2 and 3    
    for i in range(len(new_section_2)):
        new_section_2[i] = new_section_2[i].replace(new_section_2[i].split()[0],str(i+1),1)
        new_section_3[i] = new_section_3[i].replace(new_section_3[i].split()[0],str(i+1),1)
    
    # Recombine all the sections to recreate the file
    new_filelines = [f'  {len(new_section_2)}\n']
    new_filelines.extend(filelines[1])
    new_filelines.extend(new_section_1)
    new_filelines.extend(filelines[end1:start2])
    new_filelines.extend(new_section_2)
    new_filelines.extend(filelines[end2:start3])
    new_filelines.extend(new_section_3)
    new_filelines.extend(filelines[end3:])
    
    new_file = ''
    for line in new_filelines:
        new_file += line
   
    with open(savepath,'w') as f:
        f.write(new_file)
