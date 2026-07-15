# -*- coding: utf-8 -*-
"""Model config in json format"""

CFG = {

    "param": {
        "rtt": [2],
        "project_folder": 'c:\\Users\\user\\OneDrive - Technion\\B.s.c\\Technion_OpenUni\\ProjectB\\ACRLNC_Robotics_FEC\\MH_NC',
        "results_folder": 'c:\\Users\\user\\OneDrive - Technion\\B.s.c\\Technion_OpenUni\\ProjectB\\ACRLNC_Robotics_FEC\\MH_NC\\Results',
        "results_filename_base": 'Demo9',
        "results_filename": '',
        "T": 300,
        "debug": False,
        "rep": 1,
        "er_rates": [0.01],
        "er_var_ind": [0],
        "er_var_values": [0.01, 0.01, 1],
        "er_load": 'from_csv',
        "er_type": 'SINR',
        "ge_channel": [1],
        "er_series_path": '',
        "er_estimate_type": 'stat',
        "sigma": 1,
        "print_flag": False,
        "prot_type": '',
        "in_type": 'const',
        "data_storage": None,
        "beta": 1,
        "FEC_type": 'geometric',

    },

    "run_index": {
        "rep_index": 0,  # rep index
        "rtt_index": 0,  # rtt index
        "er_var_index": 0,  # er var index
        "ber_process": None,  # possion series        
    },

}

