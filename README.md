# memetic-aaai27
Material accompanying the publication “Learning Monitorable Specifications for Early Failure Detection via Robustness-Guided Memetic Search", published at The 41st Annual AAAI Conference on Artificial Intelligence (AAAI-27).

If using this material, please cite our publication as:

    @inproceedings{memeticaai27,
      title={Learning Monitorable Specifications for Early Failure Detection via Robustness-Guided Memetic Search},
      author={Brunello, Andrea and Geatti, Luca and Montanari, Angelo and Saccomanno, Nicola},
      booktitle={Proceedings of the 41st Annual AAAI Conference on Artificial Intelligence (AAAI-27)},
      year={2027}
    }



Framework usage
=================

The main entry point is the file framework.py

It accepts:

    --params
        Required path to a parameter dictionary file.
        An example, also describing the role of the parameters, is provided in the file "params_template.txt"
        The best parameters for each dataset are in the directory "pools_and_params"

    --dataset-path
        Required path to a dataset directory containing framework_train.csv and
        framework_test.csv (for example, one of those in the "dataset" directory).

    --pool
        Optional path to a previously saved pool file (e.g., those in the "dataset" directory).
        When provided, the framework skips training and evaluates the loaded pools on the given dataset.
        The pool filename and the datasets pointed by --dataset-path must match the selected dataset.

    --device
        Optional Torch device, for example cpu or cuda:0. The default is cuda:0
        when CUDA is available, otherwise cpu.

Thus, examples of calls over the cmapss dataset are:

    For training: python framework.py --params './pools_and_params/cmapss_10epochs/params.txt' --dataset-path ./dataset/cmapss --device cuda:0
        >>> For tuning relying on training and validation (the latter extracted from training), please uncomment lines 4301-4326 within framework.py
    For test: python framework.py --pool './pools_and_params/cmapss_10epochs/seed_1.pickle' --params './pools_and_params/cmapss_10epochs/params.txt' --dataset-path ./dataset/cmapss --device cuda:0



If you want to apply the framework to a new dataset
=====================================================

Both framework_train.csv and framework_test.csv must have this column layout:

    serial_number,date,<one or more feature columns>,failure

Specifically, they should be like:

    - serial_number identifies one trace and cannot be missing;
    - date is an integer, starts from 1 for every serial_number, and increases
      by exactly 1 at each new value of a time series instance;
    - rows are already ordered by date within each serial_number;
    - failure (1=yes, 0=no) is an integer and is constant within each serial_number;
    - the training file contains both failures and good traces.

Conventions regarding feature names:

    - must match ^[A-Za-z_][A-Za-z0-9_]*$;
    - may contain ASCII letters, digits, and underscores;
    - cannot start with a digit;
    - cannot be prefixes of other column names;
    - cannot be STL-reserved names (case-insensitive):
      o, h, s, y, once, historically, since, yesterday, not, or, and, imp.



Parameter dictionary constraints
================================

The "params" file provides an example and further details.
Briefly, it contains:

    - which_seed: integer in [1, 10];
    - num_epochs: integer >= 1;
    - batch_size: integer >= 1;
    - extraction_num_individuals: integer >= batch_size;
    - extraction_max_iter, extraction_patience, and
      extraction_boostrap_samples: integers >= 1;
    - extraction_early_stopping_frac and extraction_min_accuracy: in [0, 1];
    - extraction_lambda_lcb: >= 0;
    - extraction_max_far: in [0, 1);
    - extraction_min_max_height: two comma-separated integers satisfying
      1 <= minimum <= maximum;
    - extraction_mutpb and extraction_crosspb: in [0,1] and summing to at
      most 1;
    - extraction_margin_frac_elements: in [0, 0.5];
    - extraction_worst_fitness_aggregation_weight: in [0.5, 1];
    - extraction_operators: characters selected from aoinHOSIY;
    - extraction_max_good_witnesses: integer -1, meaning all, or integer > 1;
    - n_augs_failure and n_augs_good: integers >= 0;
    - noise_kind: exactly three comma-separated probabilities in [0, 1],
      ordered as Gaussian noise, drift, and time warp;
      NOTE: when augmentation is enabled, at least one noise_kind probability 
      must be positive;
    - noise_scale: in [0,1].



If you want to inspect the already extracted pools
=====================================================

The already extracted pools used in the AAAI-27 publication are in the directory "pools_and_params".
To read a pool, you can use the script "read_pools.py" within the same directory, which turns it into a CSV file.
