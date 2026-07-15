from cProfile import label
from json import load
from pickle import TRUE
import numpy as np
import matplotlib
matplotlib.use('TkAgg', force=True)
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import AutoLocator, MultipleLocator

from SimulationEnums import *
import RobotSimulationKalman


class PlotStatistics:
    def __init__(self, sim_types, comms_dict, run_mode, plot_style="curves"):
        self.sim_types = sim_types
        self.comms_dict = comms_dict
        self.plot_style = plot_style
        self.run_mode = run_mode
        self.fig = plt.figure(figsize=(8, 4))  # uniform figure size
        self.axes = {}
        self.axes['MAE-trajectory'] = self.fig.add_subplot(1, 1, 1)  # no gray background

        # storage
        self.mae_trajectory_values = []

        # Run simulations
        self.run_simulations()

        # Plot results
        if self.plot_style == "box" and self.sim_types == ["All together-UDP constant delay", "All together-SR-ARQ", "All together-ACRLNC"]:
            self.plot_mae_trajectory_box_comparison()
        elif self.plot_style == "curves":
            self.plot_mae_trajectory_comparison()
        else:
            raise ValueError("plot_style must be either 'curves' or 'box'")

    def run_simulations(self):
        for sim_type in self.sim_types:
            defs = SimulationDefs(sim_type)
            sim_num = 0
            for delayed_kalman in defs.delayed_kalman:
                for delay_window in defs.delay_windows:
                    for no_erasure in defs.no_erasures_communication:
                        for idx, communication_error in enumerate(defs.communication_errors):
                            for type_idx, communication_type in enumerate(defs.communication_types):
                                if defs.protocol == "AC-RLNC":
                                    if comms_dict["channel_type"] == "GE":
                                        s = comms_dict["s"]
                                        filename = f"Demo{sim_num}_GE_s{s}"
                                    elif comms_dict["channel_type"] == "BEC":
                                        filename = f"Demo{sim_num}_BEC"
                                    comms_dict["filename"] = filename
                                            
                                robot_simulation = RobotSimulationKalman.Simulation(
                                    time_steps=defs.time_steps,
                                    dt=defs.dt,
                                    communication_error_base=communication_error,
                                    delay_type=communication_type,
                                    no_erasures_communication=no_erasure,
                                    delay_window=delay_window,
                                    delayed_kalman=delayed_kalman,
                                    rtt=defs.rtt,
                                    comms_dict = self.comms_dict
                                )
                                
                                trajectory_average_error = np.zeros(robot_simulation.t - 1)
                                for i in range(robot_simulation.num_robots):
                                    trajectory_average_error += np.linalg.norm( robot_simulation.positions[i, :, 1:robot_simulation.t] - robot_simulation.positions_estimation[i, :, 1:robot_simulation.t, robot_simulation.t-1], axis=0)
                                trajectory_average_error = trajectory_average_error / robot_simulation.num_robots
                                
                                M = 200  # number of past steps to consider
                                tot_mae_trajectory = np.zeros(robot_simulation.t - 1)

                                for t in range(1, robot_simulation.t):

                                    K = min(M, t+1)  # number of valid past steps

                                    # reset accumulator for this timestep
                                    for i in range(robot_simulation.num_robots):
                                        for tTraj in range(max(0, t - K +1), t+1):
                                            tot_mae_trajectory[t-1] += np.linalg.norm(
                                                robot_simulation.positions[i, :, tTraj] -
                                                robot_simulation.positions_estimation[i, :, tTraj, t]
                                            )

                                    # divide AFTER all robots & timesteps have been summed
                                    tot_mae_trajectory[t-1] = tot_mae_trajectory[t-1] / (robot_simulation.num_robots * K)

                                label_text = getattr(defs, "legend_label",
                                                     f"ε = {communication_error}, Dly, {defs.protocol}, I-ReE")
                                self.mae_trajectory_values.append(
                                    (tot_mae_trajectory,
                                     trajectory_average_error,
                                     communication_error,
                                     defs.protocol,
                                     label_text)
                                )
                                sim_num += 1
                        if no_erasure:
                            break

    def plot_mae_trajectory_comparison(self):
        ax = self.axes['MAE-trajectory']

        # Determine global y-axis limits
        global_max = max([np.max(mae[0]) for mae in self.mae_trajectory_values])

        if self.run_mode == "original":
            color_map = {0: "blue", 0.2: "red", 0.4: "green", 0.6: "orange", 0.8: "purple", 1: "black"}
            protocol_offsets = {"UDP": 0, "SR-ARQ": 50, "AC-RLNC": 100}
            style_map = {
                "UDP":     {"linestyle": "-",  "marker": "o", "markevery": 200},
                "SR-ARQ":  {"linestyle": "--", "marker": "s", "markevery": 200},
                "AC-RLNC": {"linestyle": ":",  "marker": "D", "markevery": 200}
            }

            for mae_values, _,  erasure_prob, protocol, label_text in self.mae_trajectory_values:
                style = style_map.get(protocol, {"linestyle": "-", "marker": None, "markevery": None})
                offset = protocol_offsets.get(protocol, 0)
                markevery = list(range(offset, len(mae_values), 200))

                ax.plot(mae_values,
                        label=label_text,
                        color=color_map.get(erasure_prob, "gray"),
                        linestyle=style["linestyle"],
                        marker=style["marker"],
                        markevery=markevery,
                        markersize=6,
                        linewidth=2)

        elif self.run_mode == "four_cases":
            colors = ["darkblue", "darkred", "darkgreen", "darkorange"]
            for idx, (mae_values, _, _, _, label_text) in enumerate(self.mae_trajectory_values):
                ax.plot(mae_values,
                        label=label_text,
                        color=colors[idx % len(colors)],
                        linewidth=2)

        elif self.run_mode == "single":
            color_map = {0: "blue", 0.2: "red", 0.4: "green", 0.6: "orange", 0.8: "purple", 1: "black"}
            for mae_values, _, erasure_prob, protocol, label_text in self.mae_trajectory_values:
                ax.plot(mae_values,
                        label=label_text,
                        color=color_map.get(erasure_prob, "gray"),
                        linewidth=2)

        # Y-axis starts at 0
        ax.set_ylim(bottom=0, top=global_max*1.05)
        ax.set_xlim(left=0)   # <-- Force X-axis to start at 0
        ax.xaxis.set_major_locator(AutoLocator())
        ax.yaxis.set_major_locator(MultipleLocator(1))
        ax.grid(True)


        ax.set_xlabel("Time Slots")
        ax.set_ylabel("Estimation Error [m]")

        # Legend inside the plot
        ax.legend(loc="best")

    def plot_mae_trajectory_box_comparison(self):
        ax = self.axes['MAE-trajectory']

        start_slot = 100
        start_idx = start_slot - 1

        protocols = ["UDP", "SR-ARQ" , "AC-RLNC"]
        epsilons = [0, 0.2, 0.4, 0.6, 0.8, 1]

        color_map = {
            0: "blue",
            0.2: "red",
            0.4: "green",
            0.6: "orange",
            0.8: "purple",
            1: "black",
        }

        data = {}

        # Use final-time trajectory error
        for _, trajectory_average_error, erasure_prob, protocol, _ in self.mae_trajectory_values:
            data[(protocol, erasure_prob)] = trajectory_average_error[start_idx:]

        group_width = 0.82
        n_eps = len(epsilons)
        box_width = group_width / n_eps * 0.85
        x_centers = np.arange(len(protocols)) + 1

        box_data = []
        positions = []
        box_colors = []

        for p_idx, protocol in enumerate(protocols):
            for e_idx, eps in enumerate(epsilons):
                key = (protocol, eps)

                if key not in data:
                    continue

                pos = (
                    x_centers[p_idx]
                    - group_width / 2
                    + (e_idx + 0.5) * (group_width / n_eps)
                )

                box_data.append(data[key])
                positions.append(pos)
                box_colors.append(color_map[eps])

        bp = ax.boxplot(
            box_data,
            positions=positions,
            widths=box_width,
            patch_artist=True,
            showfliers=False,
            showmeans=True,
            medianprops={"color": "white", "linewidth": 1.2},
            meanprops={
                "marker": "o",
                "markerfacecolor": "white",
                "markeredgecolor": "black",
                "markersize": 3.5,
            },
        )

        for patch, color in zip(bp["boxes"], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
            patch.set_edgecolor("black")
            patch.set_linewidth(0.8)

        for key in ["whiskers", "caps"]:
            for item in bp[key]:
                item.set_color("black")
                item.set_linewidth(0.8)

        ax.set_xticks(x_centers)
        ax.set_xticklabels(protocols)
        ax.set_xlim(0.5, len(protocols) + 0.5)

        ax.set_xlabel("Transport Protocol")
        ax.set_ylabel("Trajectory Estimation Error [m]")
        ax.grid(True, axis="y", alpha=0.3)

        legend_handles = [
            Patch(
                facecolor=color_map[eps],
                edgecolor="black",
                label=fr"$\epsilon={eps:g}$"
            )
            for eps in epsilons
        ]

        ax.legend(
            handles=legend_handles,
            title=r"Erasure Probability",
            loc="best",
            ncol=2,
            fontsize=8,
            title_fontsize=8,
        )
        
        # ax.text(
        #     0.02, 0.98,
        #     r"Fixed delay: $\mathrm{RTT}=4$ slots",
        #     transform=ax.transAxes,
        #     ha="left",
        #     va="top",
        #     fontsize=8,
        #     bbox=dict(facecolor="white", edgecolor="black", alpha=0.8, linewidth=0.5)
        # )

    
class SimulationDefs:
    def __init__(self, sim_type):
        # === Original modes ===
     
        if sim_type == "All together-UDP constant delay":
            self.no_erasures_communication = [False]
            self.communication_errors = [0, 0.2, 0.4, 0.6, 0.8, 1]
            self.communication_types = [Delay.UDP]
            self.protocol = 'UDP'
            self.delay_windows = [10]
            self.dt = 0.1
            self.time_steps = 2001
            self.delayed_kalman = [True]
            self.rtt = 4

        if sim_type == "All together-ACRLNC":
            self.no_erasures_communication = [False]
            self.communication_errors = [0, 0.2, 0.4, 0.6, 0.8, 1]
            self.communication_types = [Delay.ACRLNC]
            self.protocol = 'AC-RLNC'
            self.delay_windows = [10]
            self.dt = 0.1
            self.time_steps = 2001
            self.delayed_kalman = [True]
            self.rtt = 4

        if sim_type == "All together-SR-ARQ":
            self.no_erasures_communication = [False]
            self.communication_errors = [0, 0.2, 0.4, 0.6, 0.8, 1]
            self.communication_types = [Delay.SRARQ]
            self.protocol = 'SR-ARQ'
            self.delay_windows = [10]
            self.dt = 0.1
            self.time_steps = 2001
            self.delayed_kalman = [True]
            self.rtt = 4

        # === Estimator evalution cases ===
        if sim_type == "Ideal world":
            self.no_erasures_communication = [True]
            self.communication_errors = [0]
            self.communication_types = [Delay.IDEAL]
            self.protocol = 'UDP'
            self.delay_windows = [np.inf]
            self.dt = 0.1
            self.time_steps = 2001
            self.delayed_kalman = [False]
            self.rtt = 4
            
            self.legend_label = r"$\epsilon = 0$, No Dly, No I-ReE"

        if sim_type == "Delayed message":
            self.no_erasures_communication = [True]
            self.communication_errors = [0]
            self.communication_types = [Delay.UDP]
            self.protocol = 'UDP'
            self.delay_windows = [np.inf]
            self.dt = 0.1
            self.time_steps = 2001
            self.delayed_kalman = [False]
            self.rtt = 4
            self.legend_label = r"$\epsilon = 0$, one-way Dly, No I-ReE"

        if sim_type == "No communication":
            self.no_erasures_communication = [False]
            self.communication_errors = [1]
            self.communication_types = [Delay.UDP]
            self.protocol = 'UDP'
            self.delay_windows = [np.inf]
            self.dt = 0.1
            self.time_steps = 2001
            self.delayed_kalman = [False]
            self.rtt = 4
            self.legend_label = r"$\epsilon = 1$, one-way Dly, No I-ReE"

        if sim_type == "I-ReE":
            self.no_erasures_communication = [True]
            self.communication_errors = [0]
            self.communication_types = [Delay.UDP]
            self.protocol = 'UDP'
            self.delay_windows = [10]
            self.dt = 0.1
            self.time_steps = 2001
            self.delayed_kalman = [True]
            self.rtt = 4
            self.legend_label = r"$\epsilon = 0$, one-way Dly, I-ReE"
        
        


if __name__ == "__main__":
    # communication settings 
    comms_dict = {}
    comms_dict["channel_type"] = "BEC" # "GE" or "BEC"
    if comms_dict["channel_type"] == "GE":
        comms_dict["s"] = 0.1 # only relevant for GE
    comms_dict["load_protocol_sim"] = True # whether to run the AC-RLNC protocol simulation or load from file
    comms_dict["number_of_hops"] = 1 # number of hops in the network (for only for sr-arq and udp)
    
    
    # Choose which mode to run: "IReE_and_Protocols", "four_cases", or "single"
    run_mode = "IReE_and_Protocols"  
    plot_style = "box"  # "curves" or "box"
    
    if run_mode == "IReE_and_Protocols":
        sim_types = ["All together-UDP constant delay", "All together-SR-ARQ","All together-ACRLNC"]
        plot_filename = "IReE_and_Protocols"
    elif run_mode == "four_cases":
        sim_types = ["Ideal world", "Delayed message", "No communication", "I-ReE"]
        plot_filename = "PlotsAB"
    elif run_mode == "single":
        sim_types = ["All together-SR-ARQ"]
        plot_filename = "PlotD"
        

    plotter = PlotStatistics(sim_types, comms_dict, run_mode,plot_style=plot_style)

    # Save as PNG and PDF (vector format)
    plt.savefig(f"{plot_filename}.png", bbox_inches="tight", format="png", dpi=300)
    plt.savefig(f"{plot_filename}.pdf", bbox_inches="tight", format="pdf")
