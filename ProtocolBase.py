from fileinput import filename
import importlib
import os
import numpy as np
from MH_NC.utils import config_manager
from MH_NC.run.run_all import main_run
from SR_ARQ.main import selective_repeat_arq
#from SR_ARQ.main_multihop_fixed import selective_repeat_arq
 

def hard_reset_matplotlib():
    import matplotlib
    import matplotlib.pyplot as plt
    # close every figure & stop any animation timers
    plt.close('all')
    try:
        # belt & suspenders: ensure pyplot globals are cleared
        from matplotlib import _pylab_helpers
        _pylab_helpers.Gcf.destroy_all()
    except Exception:
        pass
    # reset rcParams (styles, figure sizes, etc.) so nothing leaks
    matplotlib.rcParams.update(matplotlib.rcParamsDefault)
    # ensure interactive mode is off
    plt.ioff()

import os
import numpy as np

###################################### utility functions for loading erasure series and beta rounding ##########################################
def load_rx_series(project_folder, eps, series_id, comms_dict, T=None):
    channel_type = comms_dict["channel_type"]
    number_of_hops = comms_dict["number_of_hops"]

    fn = f"{channel_type}_series_eps_{eps:.2f}_series_{series_id}.csv"
    rx = []

    for ch in range(number_of_hops):
        if channel_type == "GE":
            s = comms_dict['s']
            path = os.path.join(project_folder, "Data", f"GE_s_{s}_g_0_b_1", f"ch_{ch}", fn)
        elif channel_type == "BEC":
            path = os.path.join(project_folder, "Data", "BEC", f"ch_{ch}", fn)
        else:
            raise ValueError(f"Unsupported channel_type: {channel_type}")

        rx_hop = np.loadtxt(path, delimiter=",", dtype=int).reshape(-1)
        rx.append(rx_hop if T is None else rx_hop[:T])

    rx = np.array(rx)
    
    return rx[0] if number_of_hops == 1 else rx

def round_beta_for_hops(beta, RTT, number_of_hops):
    beta = int(np.ceil(beta))

    while ((beta * RTT) % number_of_hops != 0 or ((beta * RTT) // number_of_hops) % 2 != 0 or ((beta * RTT) // number_of_hops) < 2):
        beta += 1

    return beta


###################################### function for the cooperative localization simulation ##########################################

def acrlnc_run_n(T, RTT, erasure_probability, comms_dict, print_flag=False,n=2,th=0,alpha=0.11):
    folder = os.path.dirname(os.path.abspath(__file__))
    project_folder = os.path.join(folder, "MH_NC")
    if comms_dict["load_protocol_sim"] == False:
        results_folder = os.path.join(project_folder, "Results")
    else:
        results_folder = os.path.join(project_folder, "PastResults")
        
    
    if comms_dict["channel_type"] == "GE":
        ge_channel_index = 0
        fec_type = "geometric"
        alpha = 0.21
        beta = int(np.ceil((s+erasure_probability+alpha)/s))
    else:     
        ge_channel_index = comms_dict["number_of_hops"] + 1 # BEC
        fec_type = "geometric"
        beta = np.ceil(1/(max((1-erasure_probability-alpha),0.15))) # reduncency ratio 
    
    number_of_hops = comms_dict["number_of_hops"]

    beta = round_beta_for_hops(beta, RTT, number_of_hops)

    RTT_per_hop = beta * RTT // number_of_hops
    protocol_RTT = RTT_per_hop - 2 # the -2 is accounting for the processing time of the packets at each hop, which is 1 time slot for each direction (forward and backward), and in our model the processing time is included in the RTT

    
    if comms_dict["load_protocol_sim"] == False:
        if 0 < erasure_probability < 1 :
            t = int(T*beta)
            config_manager.update_configs("param", {
                "rtt": [protocol_RTT],  # rtt
                "project_folder": project_folder,  # Code folder (And data)
                "results_folder": results_folder,  # results folder
                "results_filename_base": comms_dict["filename"],  # results filename - must change each run
                "results_filename": "",
                "T": t,  # number of timesteps in each rep
                "debug": False,  # debug flag
                "rep": n*n-n,  # number of repetitions
                "er_rates": [erasure_probability],  # erasure rate of each channel: 0=perfect, 1=all erasure
                "er_var_ind": [0],  # Indices to vary - can't be empty. To have all channels at fixed rate - choose one index and set er_var_values to be one value.
                "er_var_values": [erasure_probability, erasure_probability, 1],  # Values to vary - same to all indices - star, end, steps number - overrites er_rates
                "er_load": "from_csv",  # erasure type: erasure, from_csv
                "er_type": f"GE_s_{s}_g_0_b_1", # erasure type: BEC, GE_p_0.01_g_0.1_b_1, GE_p_0.1_q_0.3_g_0.01_b_0.8, For the GE only one channel is going to be GE. GE_p_0.01_q_0.02_g_0.1_b_1
                "ge_channel": [ge_channel_index],  # GE channel index
                "er_series_path": "",  # erasure series path
                "er_estimate_type": "stat",  # genie, stat, stat_max, oracle
                "sigma": 1,  # noise variance
                "print_flag": False,  # print flag, False, True
                "prot_type": "",  # "MIXALL", "BS", "AC" 
                "in_type": "const",  # input type: ber, all ,const
                "data_storage": None,  # data storage
                "beta": beta, # when in_type is 'const' beta indicates the amount of slots between to input packets, when in_type is 'burst' it indicates the amount of continuous stream of packets  
                "FEC_type": fec_type # 'geometric' => every 1/eps, 'RTT' => every rtt 
            })
        # reloading the config
            importlib.reload(config_manager)
        # runing protocol with the new parameters 
            main_run()
            hard_reset_matplotlib()
    

# loading the results
    delay_times = -1*np.ones((int(n), int(n), int(T)), dtype=int)
    if 0 < erasure_probability < 1 :
        series_num = 0
        for i in range(int(n)):
                for j in range(int(n)):
                        if i != j:
                            file_path = os.path.join(results_folder,comms_dict["filename"], "MIXALL", f"RTT={protocol_RTT}_ER_I=0", f"dec_times_rep={series_num}_ch=1.npy")
                            dec_times = np.load(file_path)
                            limit = np.min([T,len(dec_times)])
                            delay_times[i, j, 0:limit] = (np.ceil((dec_times[:limit])/beta))-np.arange(0,limit,1)
                            series_num += 1
    elif erasure_probability == 0 : # no need for the protcol to run if there are no erasures, so we just set the delay times to be RTT/2 for all packets (except the last RTT/2 packets that are not sent)
        delay_times[:,:,:-int(RTT/2)] = int(RTT/2) 
                             
    return delay_times                     

     

def sr_arq_run_n(T, RTT, comms_dict, erasure_probability,n=2,alpha=0.11):
    folder = os.path.dirname(os.path.abspath(__file__))
    project_folder = os.path.join(folder, "MH_NC")
    
    if comms_dict["channel_type"] == "GE":
        s = comms_dict["s"]
        alpha = 0.21
        beta = int(np.ceil((s + erasure_probability + alpha) / s))
    else:
        beta = int(np.ceil(1 / max((1 - erasure_probability - alpha), 0.15)))

    print(f"initial beta: {beta}")
    
    number_of_hops = comms_dict["number_of_hops"]

    beta = round_beta_for_hops(beta, RTT, number_of_hops)

    RTT_per_hop = beta * RTT // number_of_hops
    protocol_RTT = RTT_per_hop - 2 # the -2 is accounting for the processing time of the packets at each hop, which is 1 time slot for each direction (forward and backward), and in our model the processing time is included in the RTT

    print(f"rounded beta: {beta}")
    print(f"RTT_per_hop: {RTT_per_hop}")
    
    t = int(T * beta)
    
    input_series = np.zeros(t)
    input_series[::int(beta)] = 1
    delay_times = -1*np.ones((int(n), int(n), int(T)), dtype=int)
    
    if 0 < erasure_probability < 1 :
        series_num = 0
        for i in range(n):
            for j in range(n):
                if i != j:
                    rx = load_rx_series(project_folder, erasure_probability, series_num, T=t, comms_dict = comms_dict)

                    rx = np.asarray(rx)
                    if number_of_hops == 1:
                        rx = rx.reshape(1, -1)

                    erasure_series = 1 - rx
                    dec_times = selective_repeat_arq(packet_series = input_series, erasure_series = erasure_series, RTT = protocol_RTT, T = t, window_size = 2*(int(RTT*beta)))
                    dec_times = np.array([x if x is not None else -beta for x in dec_times])
                    limit = np.min([T,len(dec_times)])
                    delay_times[i, j, 0:limit] = (np.ceil((dec_times[:limit])/beta))-np.arange(0,limit,1)
                    series_num += 1

    elif erasure_probability == 0:
        delay_times[:,:,:-int(RTT/2)] = int(RTT/2)
     
    return delay_times



def udp_run_n(T, RTT, comms_dict, erasure_probability, n=2, alpha=0.11):
    # UDP: use the same rx directly (1=received)
    folder = os.path.dirname(os.path.abspath(__file__))
    project_folder = os.path.join(folder, "MH_NC")
    
    if comms_dict["channel_type"] == "GE":
        s = comms_dict["s"]
        alpha = 0.21
        beta = int(np.ceil((s + erasure_probability + alpha) / s))
    else:
        beta = int(np.ceil(1 / max((1 - erasure_probability - alpha), 0.15)))

    print(f"initial beta: {beta}")
    
    number_of_hops = comms_dict["number_of_hops"]

    beta = round_beta_for_hops(beta, RTT, number_of_hops)

    RTT_per_hop = beta * RTT // number_of_hops
    forward_delay_per_hop = RTT_per_hop // 2

    print(f"rounded beta: {beta}")
    print(f"RTT_per_hop: {RTT_per_hop}")
    print(f"forward_delay_per_hop: {forward_delay_per_hop}")
    
    t = int(T * beta)
    
    delay_times = -1 * np.ones((int(n), int(n), int(T)), dtype=int)
    
    if 0 < erasure_probability < 1:
        series_num = 0

        t_idx = np.arange(T)
        hop_idx = np.arange(number_of_hops)[:, None]

        idx = t_idx * beta + hop_idx * forward_delay_per_hop
        valid_packets = np.all(idx < t, axis=0)

        for i in range(n):
            for j in range(n):
                if i != j:
                    rx = load_rx_series(project_folder, erasure_probability, series_num, T=t, comms_dict=comms_dict)
                    rx = np.atleast_2d(rx)

                    delay = -1 * np.ones(T, dtype=int)

                    valid_idx = idx[:, valid_packets]
                    valid_hops = np.arange(number_of_hops)[:, None]

                    hop_success = rx[valid_hops, valid_idx] == 1
                    packet_success = np.all(hop_success, axis=0)

                    delay[valid_packets] = np.where(packet_success, int(RTT / 2), -1)
                    delay_times[i, j, :] = delay

                    series_num += 1

    elif erasure_probability == 0:
        delay_times[:, :, :-int(RTT / 2)] = int(RTT / 2)

    return delay_times

################################ for debugging and quick runs ##########################################

def sr_arq_run(T, RTT, erasure_probability,n=2,alpha=0.11, beta = 1):

    rtt = int(RTT)
    t = int(T)
    
    erasure_series = np.random.binomial(n=1, p=erasure_probability, size=t)
    input_series = np.zeros(t)
    input_series[::int(beta)] = 1
    dec_times = np.zeros((int(n),int(T)))
    lenghts = np.zeros(int(n))
    
    for i in range(n):
        tmp = selective_repeat_arq(packet_series = input_series, erasure_series = erasure_series, RTT = rtt , T = t, window_size = 2*rtt)
        dec_times[i][:len(tmp)] = tmp  
        lenghts[i] = len(tmp)

    return lenghts, dec_times 

# for debugging and quick runs
def acrlnc_run(T, RTT, erasure_probability,beta = 1,n=3,print_flag=False,channel_type="BEC", filename = "Demo", s=0.1):
    # Update multiple parameters in "param" in the config file
    folder = os.path.dirname(os.path.abspath(__file__))
    project_folder = os.path.join(folder, "MH_NC")
    results_folder = os.path.join(project_folder, "Results")
    
    if channel_type == "GE":
        ge_channel_index = 0
        fec_type = "geometric"
    else:     
        ge_channel_index = 20
        fec_type = "geometric"
    
    
    config_manager.update_configs("param", {
        "rtt": [RTT],  # rtt
        "project_folder": project_folder,  # Code folder (And data)
        "results_folder": results_folder,  # results folder
        "results_filename_base": filename,  # results filename - must change each run
        "results_filename": "",
        "T": T,  # number of timesteps in each rep
        "debug": False,  # debug flag
        "rep": n,  # number of repetitions
        "er_rates": [erasure_probability, erasure_probability, erasure_probability],  # erasure rate of each channel: 0=perfect, 1=all erasure
        "er_var_ind": [0],  # Indices to vary - can't be empty. To have all channels at fixed rate - choose one index and set er_var_values to be one value.
        "er_var_values": [erasure_probability, erasure_probability, 1],  # Values to vary - same to all indices - star, end, steps number - overrites er_rates
        "er_load": "from_csv",  # erasure type: erasure, from_csv
        "er_type": f"GE_s_{s}_g_0_b_1", # erasure type: BEC, GE_s_0.01_g_0.1_b_1, GE_s_0.1_g_0.01_b_0.8, For the GE only one channel is going to be GE. GE_s_0.1_g_0.1_b_1
        "ge_channel": [ge_channel_index],  # GE channel index
        "er_series_path": "",  # erasure series path
        "er_estimate_type": "stat",  # genie, stat, stat_max, oracle
        "sigma": 1,  # noise variance
        "print_flag": print_flag,  # print flag, False, True
        "prot_type": "",  # "MIXALL", "BS", "AC" 
        "in_type": "const",  # input type: ber, all , const
        "data_storage": None,  # data storage
        "beta": beta, # when in_type is 'const' beta indicates the amount of slots between to input packets, when in_type is 'burst' it indicates the amount of continuous stream of packets  
        "FEC_type": fec_type # geometric => 1/eps, RTT => every rtt 

    })
    
# reloading the config
    importlib.reload(config_manager)

# runing protocol with the new parameters 
    main_run()
    hard_reset_matplotlib()
# loading the results
    delay_times = np.zeros((int(n),int(T)))
    for i in range(n):
        file_path =os.path.join(results_folder,filename, "MIXALL", f"RTT={RTT}_ER_I=0", f"dec_times_rep={i}_ch=3.npy")
        dec_times = np.load(file_path)
        mean_delay = np.mean(dec_times - np.arange(0,len(dec_times),1)*beta) 
                        
    return len(dec_times), mean_delay, dec_times  

################################ overtake functions ####################################################

def sr_arq_overtake(T, RTT,p_num,n=1,steps=10):
    t = int(T)
    rtt = int(RTT)-2
    
    input_series = np.zeros(t)
    input_series[:int(p_num)] = 1
    delay_times = -1*np.ones((int(n),t), dtype=int)
    
    for i in range(n):
        erasure_series = np.zeros(t)
        erasure_prob = np.round(np.linspace(0.9,0.1,steps),2)
        for j,prob in enumerate(erasure_prob):
            erasure_series[j*(t//steps):(j+1)*(t//steps)] = 1-np.random.binomial(n=1, p=1-prob, size=t//steps) # to match the acrlnc varying erasure series (same seed)
        dec_times = selective_repeat_arq(packet_series = input_series, erasure_series = erasure_series, RTT = rtt , T = t, window_size = 2*(int(RTT)))
        dec_times = np.array([x if x is not None else -1 for x in dec_times])
        delay_times[i,0:len(dec_times)] = dec_times-np.arange(0,len(dec_times),1)
    return delay_times
         
def acrlnc_overtake(T, RTT, p_num, print_flag=False,filename = "Demo",n=1, steps = 10, load = False):
    # Update multiple parameters in "param" in the config file
    folder = os.path.dirname(os.path.abspath(__file__))
    project_folder = os.path.join(folder, "MH_NC")
    if load == False:
        results_folder = os.path.join(project_folder, "Results")
    else:
        results_folder = os.path.join(project_folder, "PastResults")
    
    rtt = int(RTT)-2
    if load == False:
        t = int(T)
        config_manager.update_configs("param", {
            "rtt": [rtt],  # rtt
            "project_folder": project_folder,  # Code folder (And data)
            "results_folder": results_folder,  # results folder
            "results_filename_base": filename,  # results filename - must change each run
            "results_filename": "",
            "T": t,  # number of timesteps in each rep
            "debug": False,  # debug flag
            "rep": n,  # number of repetitions
            "er_rates": [0.9],  # erasure rate of each channel: 0=perfect, 1=all erasure
            "er_var_ind": [0],  # Indices to vary - can't be empty. To have all channels at fixed rate - choose one index and set er_var_values to be one value.
            "er_var_values": [0.9, 0.1, steps],  # Values to vary - same to all indices - star, end, steps number - overrites er_rates
            "er_load": "time_var",  # erasure type: erasure, from_csv, time_var(fro pice wise varying erasure and use with one channel only len("er_var_ind")==1)
            "er_type": "SINR", # erasure type: BEC, GE_p_0.01_g_0.1_b_1, GE_p_0.1_q_0.3_g_0.01_b_0.8, For the GE only one channel is going to be GE. GE_p_0.01_q_0.02_g_0.1_b_1
            "ge_channel": [1],  # GE channel index
            "er_series_path": "",  # erasure series path
            "er_estimate_type": "stat",  # genie, stat, stat_max, oracle
            "sigma": 1,  # noise variance
            "print_flag": print_flag,  # print flag, False, True
            "prot_type": "",  # "MIXALL", "BS", "AC" 
            "in_type": "burst",  # input type: ber, all , const, burst
            "data_storage": None,  # data storage
            "beta": p_num, # when in_type is 'const' beta indicates the amount of slots between to input packets, when in_type is 'burst' it indicates the amount of continuous stream of packets  
            "FEC_type": 'geometric' # geometric => 1/eps, RTT => every rtt 

        })
        
        # reloading the config
        importlib.reload(config_manager)

        # running protocol with the new parameters 
        main_run()
        hard_reset_matplotlib()
    # loading the results
    delay_times = -1*np.ones((int(n), int(T)), dtype=int)
    for i in range(n):
        file_path =os.path.join(results_folder,filename, "MIXALL", f"RTT={rtt}_ER_I=0", f"dec_times_rep={i}_ch=1.npy")
        dec_times = np.load(file_path)
        delay_times[i,0:len(dec_times)] = dec_times-np.arange(0,len(dec_times),1) 
            
                            
    return delay_times                  
    
    
    
if __name__ == "__main__":
    epsilon = 0.1
    s = 0.1
    alpha = 0.21
    beta = int(np.ceil(max((s+epsilon+alpha)/s,0)))
    
    comms_dict = {
        "channel_type": "BEC",
        "number_of_hops": 4,
        "s": s,
        "load_protocol_sim": False,
        "filename": "Demo7"
    }
    #print(beta)
    #print(acrlnc_run_n(T=2000, RTT=4, erasure_probability=0.2,n=2,print_flag=False,filename = "Demo7"))
    #print(acrlnc_run(T=int(beta*2000), RTT=4*(beta)-2, erasure_probability=epsilon,beta=beta,n=1,print_flag=False,channel_type="BEC", filename = "Demo0", s=s))
    #print(sr_arq_run(T=200,RTT=4,erasure_probability=0.5,n=2,beta=3))
    print(sr_arq_run_n(T=200,RTT=4,erasure_probability=0.1,n=2, comms_dict=comms_dict))
    #print(sr_arq_overtake(160,8,25,n=5))
    #print(acrlnc_overtake(T=160, RTT=8, p_num=25, print_flag=False,filename = "OT6",n=2, steps = 10))
    #print(udp_run_n(T=200,RTT=4,erasure_probability=0.4,n=2, comms_dict=comms_dict))
    #print(acrlnc_run(T=300, RTT=2, erasure_probability=epsilon,beta=4,n=1,print_flag=False,channel_type="BEC", filename = "Demo2", s=s))


#C:\Users\user\OneDrive - Technion\B.s.c\Technion_OpenUni\ProjectB\ACRLNC_Robotics_FEC
#D:\OneDrive - Technion\B.s.c\Technion_OpenUni\ProjectB\ACRLNC_Robotics_FEC