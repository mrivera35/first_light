#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 23 16:12:04 2024

@author: mattrivera
"""
import numpy as np
import os

from first_light.utils.atomic import  MASS
from first_light.utils import file_utils




def atomic_species(atom_table,pseudo_dir,pseudopotential=['pbe','kjpaw'],specified_pseudopotentials=None):
    """
    Creates a string for the atomic species argument in a QE input file. The 
    function will search the pseudopotential directory for the closest match 
    to the desired pseudopotential

    Parameters
    ----------
    atom_table : pandas DataFrame
        Table with all of the information that is available about the atoms in the CIF. 
        Shape is N_atoms x N_parameters-1 given in CIF (first parameter is always
        an atom label and is used for indices in dataframe, usually 4 other params)
    pseudo_dir : str, filepath
        Filepath to the available pseudopotential files
    pseudopotential : list of str; Default=['pbe','kjpaw']
        Pseudopotential identifiers to try to apply to all atoms
    specified_pseudopotentials : dict; Default=None
        Dict object that specifies available pseudopotentials that are different
        from the default. Of the form {atom type 1: pseudopotential file name 1, ...}
    Returns
    -------
    atomic_s : str
        str to replace the atomic_species argument in functions that alter a QE
        input file template

    """
    # Create a list of unique atoms from the atom_table
    atom_type_list = []
    for i in range(len(atom_table)):
        a_type = atom_table.loc[atom_table.index[i],'_atom_site_type_symbol']
        if a_type not in atom_type_list:
            atom_type_list.append(a_type)
    
    # Create a list of corresponding masses
    mass_list = []
    for atom_type in atom_type_list:
        mass_list.append(MASS[atom_type])
    
    # Check if any pseudopotential are specified in specified_pseudopotentials
    pp_file_names = list(np.zeros((len(atom_type_list),)))
    if specified_pseudopotentials is not None:
        for i, atom_type in enumerate(atom_type_list):
            if atom_type in list(specified_pseudopotentials.keys()):
                pp_file_names[i] = specified_pseudopotentials[atom_type]
    
    # Make a list of all available pseudopotentials
    available_pps = [pp_file for pp_file in os.listdir(pseudo_dir)]
    
    # Make a list of pseudopotential files that meet the labeling criteria in
    # pseudopotential
    for i, atom_type in enumerate(atom_type_list):
        if pp_file_names[i] == 0:
           for pp_file in available_pps:
               if all([x in pp_file for x in pseudopotential]) and pp_file.startswith(f'{atom_type}.'):
                   pp_file_names[i] = pp_file
                   break
    
    # Check to make sure that all atom types have been assigned a pseudopotential file
    for i, atom_type in enumerate(atom_type_list):
        if pp_file_names[i] == 0:
            # If there is not a pseudopotential that meets the criteria, check if
            # any pseudopotentials for the atom type are available
            if any([x.startswith(atom_type) for x in available_pps]):
                # Make a list of available pseudopotentials for the atom
                atom_available_pps = [x.startswith(f'{atom_type}.') for x in available_pps]
                possible_pps = []
                for j, pp in enumerate(atom_available_pps):
                    if pp:
                        possible_pps.append(available_pps[j])
                # Check if any of the pp criteria match and select the one that 
                # matches the most criteria
                match_count = 0
                for pp in possible_pps:
                    criteria_check = 0
                    for c in pseudopotential:
                        if c in pp:
                            criteria_check += 1
                    if criteria_check > match_count:
                        pp_file_names[i] = pp
                        
                if match_count > 0:
                    print (
                    f'{atom_type} does not have a pseudopotential file available '+
                    f'with the any specified indicators! Using {pp_file_names[i]} for now. '+
                    f'Available pseudopotentials are: {possible_pps}')
                # If no pseudopotential criteria are matched just use the first
                # available pp for the atom type
                else:
                    print (
                    f'{atom_type} does not have a pseudopotential file available '+
                    f'with the all specified indicators! Using {possible_pps[0]} for now. '+
                    f'Available pseudopotentials are: {possible_pps}')
                    # Use whichever pp happens to be first in the list of possible pps
                    # for the atom type
                    pp_file_names[i] = possible_pps[0]
            else:
                print (
                    f'No available pseudopotential for {atom_type}! Please add'+
                    ' a pseudopotential file.')

    # Create str to be inserted into input file
    atomic_s = ""
    for k, a in enumerate(atom_type_list):
        atomic_s += f"{a : <5} {mass_list[k] : <10} {pp_file_names[k]}\n"
    
    return atomic_s



def atomic_positions(atom_table):
    """
    Creates a string of atomic positions to be inserted into QE template file

    Parameters
    ----------
    atom_table : pandas DataFrame
        Table with all of the information that is available about the atoms in the CIF. 
        Shape is N_atoms x N_parameters-1 given in CIF (first parameter is always
        an atom label and is used for indices in dataframe, usually 4 other params)

    Returns
    -------
    atomic_p : str
        str to replace the atomic_positions argument in functions that alter a QE
        input file template

    """
    atomic_p = ""
    for i in range(len(atom_table)):
        a_type = atom_table.loc[atom_table.index[i],'_atom_site_type_symbol']
        x = atom_table.loc[atom_table.index[i],'_atom_site_fract_x']
        y = atom_table.loc[atom_table.index[i],'_atom_site_fract_y']
        z = atom_table.loc[atom_table.index[i],'_atom_site_fract_z']
        atomic_p += f"{a_type : <4} {x : <12} {y : <12} {z : <12}\n"
    return atomic_p



def qe_pw_template_fill_cif (template_path, save_path, cif_path, pseudo_dir,pseudopotential=['pbe','kjpaw']
                   ,specified_pseudopotentials=None, k_points=[24,24,24,0,0,0]):

    """
    Fills in QE template file with atomic information from a CIF

    Parameters
    ----------
        template_path : str
            File path to the desired template
        save_path : str
            File path to save the filled in template to
        cif_path : str
            File path to the desired CIF
        pseudo_dir : str, filepath
            Filepath to the available pseudopotential files
        pseudopotential : list of str; Default=['pbe','kjpaw']
            Pseudopotential identifiers to try to apply to all atoms
        specified_pseudopotentials : dict; Default=None
            Dict object that specifies available pseudopotentials that are different
            from the default. Of the form {atom type 1: pseudopotential file name 1, ...}
        k_points : list of int
            K-point values to use in the calculation. The first three values specify
            the k-point grid. The next three points specify the grid offsets.
            Default is [24,24,24,0,0,0]

    Returns
    -------
        None. Saves filled in template file to the save_path

    """

    with open(template_path, 'r+') as f:
        new_file = f.read()
        
    cif_info = file_utils.readcif(cif_path)
    
    atomic_s = atomic_species(cif_info[3], pseudo_dir,pseudopotential,specified_pseudopotentials)
    
    atomic_p = atomic_positions(cif_info[3])

    cell_vec = file_utils.calc_cell_vectors(cif_info[1], cif_info[2])
    
    vec_str = ""
    for i in range(3):
        vec_str += f"{cell_vec[i,0] : <10} {cell_vec[i,1] : <10} {cell_vec[i,2] : <10}\n"
    
    n_a_types = len(np.unique(cif_info[3].loc[:,'_atom_site_type_symbol']))
    
    kp = ''
    for i in k_points:
        kp+=str(i)+' '

    new_file = new_file.replace('mof',os.path.basename(cif_path).replace('_clean.cif',''))
    new_file = new_file.replace('pseudo_directory',pseudo_dir)
    new_file = new_file.replace('number_of_atoms',str(len(cif_info[3])))
    new_file = new_file.replace('number_of_atom_types',str(n_a_types))
    new_file = new_file.replace('atomic_species',atomic_s)
    new_file = new_file.replace('cell_params',vec_str)
    new_file = new_file.replace('atomic_positions',atomic_p)   
    new_file = new_file.replace('k-points',kp)

    with open(save_path, 'w') as nf:
        nf.write(new_file)
    

def qe_pw_template_fill_adsorbate (template_path, save_path, xyz_path, pseudo_dir,pseudopotential=['pbe','kjpaw']
                   ,specified_pseudopotentials=None, k_points=[4,4,4,0,0,0]):

    """
    Fills in QE template file with atomic information from a CIF

    Parameters
    ----------
        template_path : str
            File path to the desired template
        save_path : str
            File path to save the filled in template to
        xyz_path : str
            File path to the desired CIF
        pseudo_dir : str, filepath
            Filepath to the available pseudopotential files
        pseudopotential : list of str; Default=['pbe','kjpaw']
            Pseudopotential identifiers to try to apply to all atoms
        specified_pseudopotentials : dict; Default=None
            Dict object that specifies available pseudopotentials that are different
            from the default. Of the form {atom type 1: pseudopotential file name 1, ...}
        k_points : list of int
            K-point values to use in the calculation. The first three values specify
            the k-point grid. The next three points specify the grid offsets.
            Default is [24,24,24,0,0,0]

    Returns
    -------
        None. Saves filled in template file to the save_path

    """

    with open(template_path, 'r+') as f:
        new_file = f.read()
        
    atom_table = file_utils.atom_table_from_xyz(xyz_path)
    
    atomic_s = atomic_species(atom_table, pseudo_dir,pseudopotential,specified_pseudopotentials)
    
    atomic_p = ""
    for i in range(len(atom_table)):
        a_type = atom_table.loc[atom_table.index[i],'_atom_site_type_symbol']
        x = atom_table.loc[atom_table.index[i],'_cartesian_x']
        y = atom_table.loc[atom_table.index[i],'_cartesian_y']
        z = atom_table.loc[atom_table.index[i],'_cartesian_z']
        atomic_p += f"{a_type : <4} {x : <12} {y : <12} {z : <12}\n"
    
    n_a_types = len(np.unique(atom_table.loc[:,'_atom_site_type_symbol']))
    
    kp = ''
    for i in k_points:
        kp+=str(i)+' '
        
    new_file = new_file.replace('adsorbate',os.path.basename(xyz_path).replace('.xyz',''))
    new_file = new_file.replace('pseudo_directory',pseudo_dir)
    new_file = new_file.replace('number_of_atoms',str(len(atom_table)))
    new_file = new_file.replace('number_of_atom_types',str(n_a_types))
    new_file = new_file.replace('atomic_species',atomic_s)
    new_file = new_file.replace('atomic_positions',atomic_p)   
    new_file = new_file.replace('k-points',kp)
    
    with open(save_path, 'w') as nf:
        nf.write(new_file)




