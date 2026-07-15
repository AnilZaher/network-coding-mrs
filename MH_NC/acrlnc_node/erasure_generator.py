import numpy as np
import os
import matplotlib.pyplot as plt
np.random.seed(0)


def generate_poisson_events(rate, T):
    in_rate = rate
    if in_rate <= 0.3:
        eps = 0.1
    else:
        eps = 0.4
    rate += eps
    num_events = np.random.ber(rate * T)
    inter_arrival_times = np.random.exponential(1.0 / rate, num_events)
    event_times = np.cumsum(inter_arrival_times)

    # cut to two points after decimal point
    event_times = np.round(event_times)
    event_times = np.unique(event_times)
    event_times = event_times[event_times < T]
    print(f"Num events: {len(event_times)}")

    # Apply the events to the time axis
    slots_events = np.zeros(T)
    slots_events[event_times.astype(int)] = 1
    res_rate = np.sum(slots_events) / T

    if res_rate < in_rate:
        print("Error: res_rate < in_rate")

    print(f"In Rate: {in_rate}")
    print(f"Res Rate: {res_rate}")

    return slots_events


def save_series_as_txt(series, filename):

    folder = os.path.dirname(filename)
    if not os.path.exists(folder):
        os.makedirs(folder)

    np.savetxt(filename, series, fmt='%d')
    print(f"Series saved to {filename}")


def generate_and_save_multiple_series_for_rates(rates, T, N, base_filename):
    for rate in rates:
        for i in range(N):
            series = generate_poisson_events(rate, T)
            filename = f"{base_filename}\\rate_{rate}\\series_{i+1}.txt"
            save_series_as_txt(series, filename)


def generate_erasure_series_BEC(length, erasure_prob):
    """
    Generates a single erasure series for a binary erasure channel.

    Parameters:
    length (int): Length of the erasure series.
    erasure_prob (float): Probability of erasure (0 <= erasure_prob <= 1).

    Returns:
    np.ndarray: The generated erasure series, where 0 denotes erasure and 1 denotes success.
    """
    # Generate random numbers and compare to erasure probability
    random_values = np.random.rand(length)
    erasure_series = np.where(random_values < erasure_prob, 0, 1)
    return erasure_series


def generate_erasure_series_GE(length, q, s, erasure_prob_good, erasure_prob_bad):
    """
    Generates an erasure series for a Gilbert-Elliot channel.

    Parameters:
    length (int): Length of the erasure series.
    q (float): Probability of transitioning from "good" to "bad" state.
    s (float): Probability of transitioning from "bad" to "good" state.
    erasure_prob_good (float): Erasure probability in the "good" state.
    erasure_prob_bad (float): Erasure probability in the "bad" state.

    Returns:
    np.ndarray: The generated erasure series, where 0 denotes erasure and 1 denotes success.
    """
    # Initialize the series and the starting state (0 for good, 1 for bad)
    series = np.zeros(length, dtype=int)
    state = 0  # Start in the "good" state

    for i in range(length):
        # Generate the erasure based on the current state
        if state == 0:  # Good state
            series[i] = 1 if np.random.rand() > erasure_prob_good else 0
            # Transition to bad state with probability p
            if np.random.rand() < q:
                state = 1
        else:  # Bad state
            series[i] = 1 if np.random.rand() > erasure_prob_bad else 0
            # Transition to good state with probability q
            if np.random.rand() < s:
                state = 0

    return series


def create_and_save_erasure_series(r, length, eps_list, main_path, channels_num, channel_type, **kwargs):
    """
    Generates R erasure series for varying epsilons and saves them in different subfolders under the main path.
    Allows selection between BEC and Gilbert-Elliot channels.

    Parameters:
    r (int): Number of erasure series to generate per epsilon.
    length (int): Length of each erasure series.
    eps_list (list of float): List of erasure probabilities (eps values for BEC, reference for GE).
    main_path (str): Main directory path ('BEC' or 'GilbertElliot'), containing subfolders where the series will be saved.
    channels_num (int): Number of channels to create.
    channel_type (str): Type of channel ('BEC' or 'GE').
    **kwargs: Additional parameters for Gilbert-Elliot channel (p, q, erasure_prob_good, erasure_prob_bad).

    Returns:
    None
    """
    # Create the main path if it doesn't exist
    if not os.path.exists(main_path):
        os.makedirs(main_path)

    # Loop over the channels (e.g., ch_0, ch_1, ...)
    for channel_num in range(channels_num):
        channel_path = os.path.join(main_path, f"ch_{channel_num}")

        # Ensure the subfolder exists
        if not os.path.exists(channel_path):
            os.makedirs(channel_path)

        for eps in eps_list:
            for i in range(r):
                # Generate the erasure series based on channel type
                if channel_type == "BEC":
                    series = generate_erasure_series_BEC(length, eps)
                elif channel_type == "GE":
                    s = kwargs['s']
                    erasure_prob_bad = kwargs['erasure_prob_bad']
                    erasure_prob_good = kwargs['erasure_prob_good']
                    series = generate_erasure_series_GE(length, q=eps, s=s, erasure_prob_good=erasure_prob_good, erasure_prob_bad=erasure_prob_bad)
                else:
                    raise ValueError(f"Unsupported channel type: {channel_type}")

                # Create a filename based on the epsilon value and series index
                filename = os.path.join(channel_path, f"{channel_type}_series_eps_{eps:.2f}_series_{i}.csv")

                # Save the series to a CSV file
                np.savetxt(filename, series, fmt='%d', delimiter=',')
                print(f"{channel_type} Series {i + 1} for eps={eps} saved in {channel_path}")


def read_erasure_series_for_eps(eps, r, channel_num, main_path):
    """
    Reads R erasure series from a specific channel's subfolder for a given epsilon.

    Parameters:
    eps_hist (float): The erasure probability (epsilon) to load the series for.
    r (int): The number of series to read.
    channel_num (int): The channel number (1-5) corresponding to the subfolder.
    main_path (str): Main directory path ('BEC'), containing subfolders where the series are stored.

    Returns:
    list of np.ndarray: A list of R erasure series read from the files.
    """
    channel_path = os.path.join(main_path, f"ch_{channel_num}")
    series_list = []

    for i in range(r):
        # Create the filename based on the epsilon value and series index
        filename = os.path.join(channel_path, f"erasure_series_eps_{eps:.2f}_series_{i}.csv")

        if os.path.exists(filename):
            # Load the series from the file
            series = np.loadtxt(filename, delimiter=',').astype(int)
            series_list.append(series)
            print(f"Series {i} for eps_hist={eps} loaded from {filename}")
        else:
            print(f"File {filename} not found.")

    return series_list


def plot_erasure_series(series_list, eps):
    """
    Plots the erasure series and displays the amount of erasures (zeros) in the legend.

    Parameters:
    series_list (list of np.ndarray): The erasure series to plot.
    eps_hist (float): The epsilon value for the series being plotted.

    Returns:
    None
    """
    plt.figure(figsize=(10, 6))

    for i, series in enumerate(series_list, 1):
        # Count the number of erasures (zeros)
        num_erasures = np.sum(series == 0)

        # Plot the series with markers
        plt.plot(series, label=f"Series {i}, Erasures: {num_erasures}")

    # Set plot title and labels
    plt.title(f"Erasure Series for eps_hist={eps}")
    plt.xlabel("Timestep")
    plt.ylabel("Value (0=Erasure, 1=Success)")

    # Add a legend
    plt.legend()

    # Show the plot
    plt.show()


# Generate ber events
# rates = np.round(np.arange(0.1, 0.9, 0.1), 2)  # Rates from 0.1 to 0.8
# T = 10000
# N = 100
# base_filename = r"C:\Users\adina\Technion\Research\MH_Project\Code\Data\ber_Events"
# generate_and_save_multiple_series_for_rates(rates, T, N, base_filename)

script_dir = os.path.dirname(os.path.abspath(__file__))
project_folder = os.path.dirname(os.path.dirname(script_dir)) 
data_folder = os.path.join(project_folder, "MH_NC", "Data")

# Parameters for BEC
r = 100  # Number of series to generate per epsilon
channels_num = 10  # Number of channels to generate series for
length = 50000  # Length of each series
eps_list = np.arange(0, 1, 0.1)  # Different erasure probabilities
channel_type = "BEC"  # "BEC" or "GE"

# Generate and save BEC series
if channel_type == "BEC":
    main_path=os.path.join(data_folder, channel_type)
    create_and_save_erasure_series(r, length, eps_list, main_path, channels_num, channel_type="BEC")

elif channel_type == "GE":

    # Parameters for Gilbert-Elliot channel
    q = eps_list  # Probability of transitioning from "good" to "bad" - (q)
    s = 0.1  # Probability of transitioning from "bad" to "good" - (s)
    erasure_prob_good = 0  # Erasure probability in the "good" state
    erasure_prob_bad = 1  # Erasure probability in the "bad" state

    main_path = os.path.join(data_folder,f"GE_s_{s}_g_{erasure_prob_good}_b_{erasure_prob_bad}")

    
    # main_path = os.path.join('data', 'adina', 'MH_Project', 'Data', f'GE_p_{p}_g_{erasure_prob_good}_b_{erasure_prob_bad}')
    
    # Generate and save GE series
    create_and_save_erasure_series(
        r,
        length,
        eps_list,
        main_path,
        channels_num,
        channel_type=channel_type,
        s=s,
        erasure_prob_good=erasure_prob_good,
        erasure_prob_bad=erasure_prob_bad,
    )
