# -*- coding: utf-8 -*-
"""Model config in json format"""

CFG = {

    "param": {
        "rtt": [6],
        "project_folder": 'c:\\Users\\user\\OneDrive - Technion\\B.Sc\\OpenUni_Technion\\ProjectB\\ACRLNC_Robotics_FEC\\MH_NC',
        "results_folder": 'c:\\Users\\user\\OneDrive - Technion\\B.Sc\\OpenUni_Technion\\ProjectB\\ACRLNC_Robotics_FEC\\MH_NC\\Results',
        "results_filename_base": 'OT3',
        "results_filename": '',
        "T": 160,
        "debug": False,
        "rep": 1,
        "er_rates": [0.9],
        "er_var_ind": [0],
        "er_var_values": [0.9, 0.1, 10],
        "er_load": 'time_var',
        "er_type": 'SINR',
        "ge_channel": [1],
        "er_series_path": '',
        "er_estimate_type": 'stat',
        "sigma": 1,
        "print_flag": False,
        "prot_type": '',
        "in_type": 'burst',
        "data_storage": None,
        "beta": 25,
        "FEC_type": 'geometric',

    },

    "run_index": {
        "rep_index": 0,  # rep index
        "rtt_index": 0,  # rtt index
        "er_var_index": 0,  # er var index
        "ber_process": None,  # possion series        
    },

}

