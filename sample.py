import numpy as np

def hgf_ibrb_preprocess_func(self, raw_data, general_info, additional_args):
    # Extract from raw_data
    subjIDs = raw_data["subjid"]
    trialNums = raw_data["trialnum"]
    raw_u = raw_data["u"]
    raw_y = raw_data["y"]

    # Use general_info(s) about raw_data
    subjs = general_info['subjs']
    n_subj = general_info['n_subj']
    t_max = general_info['t_max']

    # Initialize (model-specific) data arrays
    u = np.full((n_subj, t_max), -1, dtype=int)
    y = np.full((n_subj, t_max), -1, dtype=int)

    # Write from raw_data to the data arrays
    subjs_in_order = list(dict.fromkeys(subjs))
    id_map = {str(s): idx for idx, s in enumerate(subjs_in_order)}
    data_length = len(subjIDs)
    for i in range(data_length):
        n = id_map[str(subjIDs[i])]
        t = int(trialNums[i]) - 1
        if raw_u[i] in (0, 1):
            u[n, t] = int(raw_u[i])
        if raw_y[i] in (0, 1):
            y[n, t] = int(raw_y[i])

    # Wrap into a dict for cmdstanpy
    data_list = {
        "N": n_subj,
        "T": t_max,
        "L": additional_args.get('L'),
        "u": u,
        "y": y,
        "input_first": 1 if additional_args.get('input_first') else 0,

        "mu0": additional_args.get('mu0'),
        "sigma0": additional_args.get('sigma0'),

        "kappa_lower": additional_args.get('kappa_lower'),
        "kappa_upper": additional_args.get('kappa_upper'),
        "omega_lower": additional_args.get('omega_lower'),
        "omega_upper": additional_args.get('omega_upper'),
        "zeta_lower": additional_args.get('zeta_lower'),
        "zeta_upper": additional_args.get('zeta_upper'),
    }

    # Returned data_dict will directly be passed to cmdstanpy
    return data_list

def igt_preprocess_func(self, raw_data, general_info, additional_args):
    # Iterate through grouped_data
    subj_group = iter(general_info['grouped_data'])

    # Use general_info(s) about raw_data
    # subjs = general_info['subjs']
    n_subj = general_info['n_subj']
    t_subjs = general_info['t_subjs']
    t_max = general_info['t_max']

    # Initialize (model-specific) data arrays
    y_data = np.full((n_subj, t_max), -1, dtype=int)
    rl_matrix = np.full((n_subj, t_max), 0, dtype=float)

    # Write from subj_data to the data arrays
    for s in range(n_subj):
        _, subj_data = next(subj_group)
        t = t_subjs[s]
        y_data[s][:t] = subj_data['choice']
        rl_matrix[s][:t] = subj_data['gain'] - np.abs(subj_data['loss'])

    # Use additional_args if provided
    payscale = additional_args.get('payscale', 100)

    # Wrap into a dict for cmdstanpy
    data_dict = {
        'N': n_subj,
        'T': t_max,
        'Tsubj': t_subjs,
        'choice': y_data,
        'outcome': rl_matrix / payscale,
        'sign_out': np.sign(rl_matrix),
    }

    # Returned data_dict will directly be passed to cmdstanpy
    return data_dict
