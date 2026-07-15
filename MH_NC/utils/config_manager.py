import os
import importlib
from MH_NC.utils import config  # Ensure correct import

CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.py")

def reload_config():
    """Reloads the config module to reflect changes."""
    importlib.reload(config)

def update_configs(main_key, updates):
    """Updates multiple parameters in config.py and preserves formatting."""
    with open(CONFIG_FILE, "r") as file:
        lines = file.readlines()

    new_lines = []
    inside_target_dict = False

    for line in lines:
        stripped_line = line.strip()

        # Identify the dictionary we're modifying
        if stripped_line.startswith(f'"{main_key}"') or stripped_line.startswith(f"'{main_key}'"):
            inside_target_dict = True

        if inside_target_dict:
            for sub_key, value in updates.items():
                if stripped_line.startswith(f'"{sub_key}"') or stripped_line.startswith(f"'{sub_key}'"):
                    new_lines.append(f'        "{sub_key}": {repr(value)},\n')
                    break
            else:
                new_lines.append(line)
        else:
            new_lines.append(line)

        if inside_target_dict and stripped_line.endswith("},"):  # End of the target dictionary
            inside_target_dict = False

    with open(CONFIG_FILE, "w") as file:
        file.writelines(new_lines)

    reload_config()
    #print(f"Updated {updates} in {main_key}")

def get_config_value(main_key, sub_key):
    """Fetches a specific value from the config dictionary."""
    reload_config()
    return config.config.get(main_key, {}).get(sub_key, None)
