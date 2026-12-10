########## Other hyperparameters, not likely to be changed, thus not considered in the input params file

float_precision = 'double' # half, single, double: reducing precision is useful to reduce GPU memory footprint
    
gpu_chunk_size_time = 300 # to chunk the traces over the temporal dimension while evaluating the robustnesses on the GPU (reduces GPU memory footprint)
gpu_chunk_size_instances = 100 # to chunk the traces over the instance dimension while evaluating the robustnesses on the GPU (reduces GPU memory footprint)

selection_mode = 'best' # individuals selection mode: "best" or "elitist_tournament" (Default and recommended one is: best)
opti_iterations = 30 # how many optimization steps to perform in optimize constants



########## Importing the necessary packages
import argparse
from ast import literal_eval
import json
import os
import warnings
import io
import numpy.ma as ma
import numpy as np
import pandas as pd
import time
import datetime
from pathlib import Path
import torch
from torch import Tensor
from typing import Optional, Tuple
from scipy.optimize import minimize
from collections import deque
# !pip install pathos
from pathos.multiprocessing import ProcessPool
import multiprocessing
import pickle
from lark import Lark, Transformer, Tree
import random
import copy
from tsaug import AddNoise, TimeWarp, Convolve, Drift, Pool, Crop
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix
import re
from functools import partial, reduce
from tqdm import tqdm
# rtamt repos version 
# https://github.com/nickovic/rtamt
import rtamt # dense/discrete time online and offline library
from rtamt.pastifier.stl.horizon import StlHorizon
from rtamt import RTAMTException
import wandb
import math

from operator import add






##########  Setting stuff and handling call parameters

def seed_all_stuff(seed_in):
    random.seed(seed_in)
    np.random.seed(seed_in)
    torch.manual_seed(seed_in)

seed_all_stuff(42)


def parse_cli_args():
    parser = argparse.ArgumentParser(
        description="Run the framework with required --params and optional --device and --pool."
    )
    parser.add_argument(
        "--dataset-path",
        dest="dataset_path",
        type=existing_dir,
        required=True,
        help="Path to framework_train snd framework_test CSVs.",
    )
    parser.add_argument(
        "--params",
        dest="params_file",
        type=existing_file,
        required=True,
        help="Path to the param dict file.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device, for example cuda:0. Defaults to cuda:0 if available, otherwise cpu.",
    )
    parser.add_argument(
        "--pool",
        type=existing_file,
        default=None,
        help="Optional path to an already trained pool, to run the framework in test mode.",
    )
    return parser.parse_args()

def resolve_device(device_name):
    resolved_name = device_name or ("cuda:0" if torch.cuda.is_available() else "cpu") # Sets resolved_name to device_name only if device_name is not None
    resolved_device = torch.device(resolved_name)

    if resolved_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA requested but not available: {resolved_name}")
        if resolved_device.index is not None and resolved_device.index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device index out of range: {resolved_name}")

    return resolved_name, resolved_device

# These two parameters are set when the script is called (see code fragment at the very bottom)
gpu_index = None
device = None


if float_precision == 'half':
    torch.set_default_dtype(torch.float16)
    torch_float_precision = torch.float16
    torch_int_precision = torch.int16
    numpy_float_precision = np.float16
    numpy_int_precision = np.int16
    allclose_tolerance = 1e-2
elif float_precision == 'single':
    torch.set_default_dtype(torch.float32)
    torch_float_precision = torch.float32
    torch_int_precision = torch.int32
    numpy_float_precision = np.float32
    numpy_int_precision = np.int32
    allclose_tolerance = 1e-4
elif float_precision == 'double':
    torch.set_default_dtype(torch.float64)
    torch_float_precision = torch.float64
    torch_int_precision = torch.int64
    numpy_float_precision = np.float64
    numpy_int_precision = np.int64
    allclose_tolerance = 1e-7
else:
    raise ValueError(f"Unsupported float precision: {float_precision}")




##########  Generic helper functions used throughout the script

def existing_file(path_str):
    path = Path(path_str).expanduser()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"File not found: {path}")
    return path

def existing_dir(path_str):
    path = Path(path_str).expanduser()
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"Directory not found: {path}")
    return path

def load_params_dict(dict_path):
    with dict_path.open("r", encoding="utf-8") as file:
        return literal_eval(file.read())


def clip_normalized_signal_array(signal_values):
    clipped_values = np.asarray(signal_values, dtype=numpy_float_precision)
    np.clip(clipped_values, 0.0, 1.0, out=clipped_values)
    return clipped_values


def scale_and_clip_signal_df(signal_df, scaler):
    return clip_normalized_signal_array(scaler.transform(signal_df))





############# BEGIN: This is some auxiliary code used to speed up the good traces augmentation step
# Read-only state used by worker processes to avoid sending full trace arrays per map call.
GOOD_AUG_WORKER_STATE = {
    "numpy_data": None,
    "serial_to_indices": None,
    "column_names": None,
    "seed": None,
    "n_augs_good": None,
    "sensor_columns": None,
    "noise_scale": None,
    "noise_kind": None,
}


def set_good_aug_worker_state(numpy_data, serial_to_indices, column_names, seed, n_augs_good, sensor_columns, noise_scale, noise_kind):
    GOOD_AUG_WORKER_STATE["numpy_data"] = numpy_data
    GOOD_AUG_WORKER_STATE["serial_to_indices"] = serial_to_indices
    GOOD_AUG_WORKER_STATE["column_names"] = column_names
    GOOD_AUG_WORKER_STATE["seed"] = seed
    GOOD_AUG_WORKER_STATE["n_augs_good"] = n_augs_good
    GOOD_AUG_WORKER_STATE["sensor_columns"] = sensor_columns
    GOOD_AUG_WORKER_STATE["noise_scale"] = noise_scale
    GOOD_AUG_WORKER_STATE["noise_kind"] = noise_kind


def clear_good_aug_worker_state():
    for k in GOOD_AUG_WORKER_STATE:
        GOOD_AUG_WORKER_STATE[k] = None


def help_augmented_traces_by_serial(serial_number):
    row_indices = GOOD_AUG_WORKER_STATE["serial_to_indices"].get(serial_number)
    if row_indices is None or len(row_indices) == 0:
        return []
    unit_np_data = GOOD_AUG_WORKER_STATE["numpy_data"][row_indices]
    data_df = pd.DataFrame(unit_np_data, columns=GOOD_AUG_WORKER_STATE["column_names"])
    return get_augmented_traces(
        data_df,
        serial_number,
        len(row_indices),
        GOOD_AUG_WORKER_STATE["seed"],
        GOOD_AUG_WORKER_STATE["n_augs_good"],
        GOOD_AUG_WORKER_STATE["sensor_columns"],
        GOOD_AUG_WORKER_STATE["noise_scale"],
        GOOD_AUG_WORKER_STATE["noise_kind"],
    )
############# END: This is some auxiliary code used to speed up the good traces augmentation step



############# BEGIN: This is some auxiliary code used to speed up the failure traces augmentation step
# Read-only state used by worker processes to avoid sending full trace arrays per map call.
FAIL_AUG_WORKER_STATE = {
    "numpy_data": None,
    "serial_to_indices": None,
    "column_names": None,
    "seed": None,
    "n_augs_failure": None,
    "sensor_columns": None,
    "noise_scale": None,
    "noise_kind": None,
}


def set_fail_aug_worker_state(numpy_data, serial_to_indices, column_names, seed, n_augs_failure, sensor_columns, noise_scale, noise_kind):
    FAIL_AUG_WORKER_STATE["numpy_data"] = numpy_data
    FAIL_AUG_WORKER_STATE["serial_to_indices"] = serial_to_indices
    FAIL_AUG_WORKER_STATE["column_names"] = column_names
    FAIL_AUG_WORKER_STATE["seed"] = seed
    FAIL_AUG_WORKER_STATE["n_augs_failure"] = n_augs_failure
    FAIL_AUG_WORKER_STATE["sensor_columns"] = sensor_columns
    FAIL_AUG_WORKER_STATE["noise_scale"] = noise_scale
    FAIL_AUG_WORKER_STATE["noise_kind"] = noise_kind


def clear_fail_aug_worker_state():
    for k in FAIL_AUG_WORKER_STATE:
        FAIL_AUG_WORKER_STATE[k] = None


def help_augmented_failure_traces_by_serial(serial_number):
    row_indices = FAIL_AUG_WORKER_STATE["serial_to_indices"].get(serial_number)
    if row_indices is None or len(row_indices) == 0:
        return []
    unit_np_data = FAIL_AUG_WORKER_STATE["numpy_data"][row_indices]
    data_df = pd.DataFrame(unit_np_data, columns=FAIL_AUG_WORKER_STATE["column_names"])
    return get_augmented_traces(
        data_df,
        serial_number,
        len(row_indices),
        FAIL_AUG_WORKER_STATE["seed"],
        FAIL_AUG_WORKER_STATE["n_augs_failure"],
        FAIL_AUG_WORKER_STATE["sensor_columns"],
        FAIL_AUG_WORKER_STATE["noise_scale"],
        FAIL_AUG_WORKER_STATE["noise_kind"],
    )
############# END: This is some auxiliary code used to speed up the failure traces augmentation step



def write_pickle(data, file):
    with open(file, "wb") as pickle_out:
        pickle.dump(data, pickle_out, protocol=pickle.HIGHEST_PROTOCOL)


def map_with_process_pool(processes, function, values):
    process_pool = ProcessPool(processes)
    try:
        process_pool.restart()
        result = process_pool.map(function, values)
    except BaseException:
        process_pool.terminate()
        raise
    else:
        process_pool.close()
        return result
    finally:
        process_pool.join()


def validate_no_missing_values(df, dataset_label):
    columns_with_missing_values = list(df.columns[df.isna().any()])
    if columns_with_missing_values:
        raise ValueError(
            f"{dataset_label}: missing values found in columns {columns_with_missing_values}"
        )





def is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


 
# Used to verify that the loaded dataset conforms to its expected format
def validate_framework_dataframe(df, dataset_label):
    required_columns = ["serial_number", "date", "failure"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"{dataset_label}: missing required columns {missing_columns}")

    if df.columns.duplicated().any():
        duplicated = list(df.columns[df.columns.duplicated()])
        raise ValueError(f"{dataset_label}: duplicated column names found: {duplicated}")

    if list(df.columns[:2]) != ["serial_number", "date"] or df.columns[-1] != "failure":
        raise ValueError(
            f"{dataset_label}: expected column order serial_number, date, [sensor colums], ..., failure; got {list(df.columns)}"
        )

    sensor_columns = list(df.columns[2:-1])
    if len(sensor_columns) == 0:
        raise ValueError(f"{dataset_label}: no sensor columns found between date and failure")

    if df["serial_number"].isna().any():
        raise ValueError(f"{dataset_label}: serial_number cannot contain missing values")
    if df["date"].isna().any():
        raise ValueError(f"{dataset_label}: date cannot contain missing values")
    if df["failure"].isna().any():
        raise ValueError(f"{dataset_label}: failure cannot contain missing values")

    is_sorted_within_serial = (df.groupby("serial_number", sort=False)["date"]
                                .apply(lambda s: s.reset_index(drop=True).equals(s.sort_values(kind="mergesort").reset_index(drop=True)))
                                .all())
    if not is_sorted_within_serial:
        raise ValueError(f"{dataset_label}: dates must already be sorted within each serial_number")

    if not pd.api.types.is_integer_dtype(df["date"]):
        raise ValueError(f"{dataset_label}: date column must have integer dtype")
    if not pd.api.types.is_integer_dtype(df["failure"]):
        raise ValueError(f"{dataset_label}: failure column must have integer dtype")

    failure_values = set(df["failure"].unique().tolist())
    if not failure_values.issubset({0, 1}):
        raise ValueError(f"{dataset_label}: failure values must be only 0/1; found {sorted(failure_values)}")

    inconsistent_failure = df.groupby("serial_number", sort=False)["failure"].nunique(dropna=False)
    inconsistent_failure = inconsistent_failure[inconsistent_failure != 1]
    if not inconsistent_failure.empty:
        bad_serials = list(inconsistent_failure.index[:10])
        raise ValueError(
            f"{dataset_label}: failure must be constant within each serial_number; invalid serials (first 10): {bad_serials}"
        )

    grouped_dates = df.groupby("serial_number", sort=False)["date"]
    for serial_number, dates in grouped_dates:
        serial_dates = dates.to_numpy(dtype=np.int64, copy=False)
        if serial_dates[0] != 1:
            raise ValueError(
                f"{dataset_label}: date must start from 1 for each serial_number; serial '{serial_number}' starts at {serial_dates[0]}"
            )
        expected_dates = np.arange(1, len(serial_dates) + 1, dtype=np.int64)
        if not np.array_equal(serial_dates, expected_dates):
            raise ValueError(
                f"{dataset_label}: date must increase by exactly 1 within each serial_number; invalid serial '{serial_number}'"
            )

    for col in sensor_columns:
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", col) is None:
            raise ValueError(
                f"{dataset_label}: invalid feature name '{col}'; feature names must start with "
                "an ASCII letter or underscore and contain only ASCII letters, digits, and underscores"
            )
        if col.lower() in {
            "o", "h", "s", "y", "once", "historically", "since", "yesterday",
            "not", "or", "and", "imp",
        }:
            raise ValueError(f"{dataset_label}: feature name '{col}' is reserved by the STL grammar")

    for ifeat, feat in enumerate(df.columns):
        for ifeat_2, feat_2 in enumerate(df.columns):
            if feat.startswith(feat_2) and ifeat != ifeat_2:
                raise ValueError(
                    f"{dataset_label}: feature names cannot be prefixes of other feature names: "
                    f"'{feat_2}' is a prefix of '{feat}'"
                )

    return sensor_columns



def tail_mean(x_in, frac, tail="lower", use_tanh=False):
    """
    Tail average, numpy version. Useful if the data contains noisy outliers.

    x: tensor of robustness values of size (n_traces), which is assumed to contain, for each trace, the robustness of the best splitting point (highest robustness);
       or, tensor of robustness values of size (n_formulas x n_traces), containing the max value for each trace and formula
    k: fraction of the elements to consider for the average; if 0, it defaults to the min or max element
    tail: "upper" = average largest values; "lower" = average smallest values
    use_tanh: if True, applied a tanh transformation to the robustnesses, to emphasize those close to 0

    Returns: tensor with the tail means for each formula. This is then used for the formula's margin calculation.
    """
    assert tail in ("upper", "lower")
    assert frac >= 0 and frac <= 0.5
    assert len(x_in.shape) == 1 or len(x_in.shape) == 2

    if use_tanh:
        # This stresses the margins which are closer to 0, keeping the domain the same as the codomain, i.e., [-1,1]
        x = np.tanh(3*x_in)
    else:
        x = x_in
    
    if len(x.shape) == 1:
        k = max(1, math.ceil(frac * len(x))) # if k = 0, then it resorts to considering just the extreme element, thus max if upper or min if lower
        if tail == "upper":
            # keep only the k largest elements (order inside the block is irrelevant for the mean)
            x_part = np.partition(x, len(x) - k)
            return x_part[-k:].mean()
        else:
            # keep only the k smallest elements
            x_part = np.partition(x, k - 1)
            return x_part[:k].mean()  # single value
    else:
        N, M = x.shape
        k = max(1, math.ceil(frac * M))
        if tail == "upper":
            # take largest k values for each row
            x_part = np.partition(x, M - k, axis=1)
            topk = x_part[:, -k:]
        else:
            # take smallest k values for each row
            x_part = np.partition(x, k - 1, axis=1)
            topk = x_part[:, :k]
        return topk.mean(axis=1)  # shape: (N,)



# Used within the pool cleanup process at the end of each epoch
# input: formulas triggerings, traces ground truths, formula margings (higher is better), formulas pool identifiers
def select_sequential_pool_drops(triggerings, ground_truth, scores, identifiers):
    """Select removable pool formulas without reducing positive-trace coverage."""
    active_positions = list(range(len(identifiers)))
    identifiers_to_drop = set()
    positives = ground_truth == 1
    negatives = ground_truth == 0

    while len(active_positions) > 0:
        active_triggerings = triggerings[active_positions] # triggerings of the remaining formulas, shape (formulas x traces)
        coverage_counts = np.sum(active_triggerings, axis=0) # number of triggerings for each trace, len = number of traces
        unique_coverage = active_triggerings & (coverage_counts == 1) # true when formula i (rows) triggers on trace j (columns) and is the only remaining formula that does so, due to broadcasting
        delta_tp = np.sum(unique_coverage[:, positives], axis=1) # for each remaining formula, on how many positive traces it is the only one which triggers
        delta_fp = np.sum(unique_coverage[:, negatives], axis=1) # for each remaining formula, on how many negative traces it is the only one which triggers

        #removable_positions = np.flatnonzero(delta_tp == 0) # positions of remaining formulas that satisfy two condition
        removable_positions = np.flatnonzero((delta_tp == 0) & (delta_fp > 0)) # positions of remaining formulas that satisfy the two conditions
        # delta_tp == 0 guarantees removal does not lose positive coverage
        # delta_fp > 0 guarantees removal immediately eliminates at least one false positive—one negative trace triggered only by that formula (optional)
        # delete formulas whose deletion preserves all currently covered positive traces and removes at least one false positive
        if len(removable_positions) == 0:
            # The loop stops when no formula can be removed
            break

        # Prefer the largest FP reduction; on ties, discard the formula with
        # the weaker worst-case robustness margin.
        selected_local_position = max(
            removable_positions.tolist(),
            key=lambda position: (
                int(delta_fp[position]),
                -float(scores[active_positions[position]]),
            ),
        )
        selected_position = active_positions.pop(selected_local_position)
        identifiers_to_drop.add(identifiers[selected_position])

    return identifiers_to_drop
            




# Class for the extraction of STL properties
class EXTRACT_STL():

    ### Fixed parameters
    early_stopping_epsilon = 1e-3 # considered tolerance in the early stopping condition
    accepted_types = ['float'] # accepted types for the signal columns

    ### Variable holding the hyperparameters with which the framework has been called
    hyperparams = None

    ### Parameters initialized when creating the class
    signal_columns = None # columns considered for the property generation process
    column_types = None # data types of the columns considered for the property generation process
    processes = None # number of cores to use for multiprocessing
    seed_in = None # random seed
    min_max_height = None # minimum and maximum height of the formulas parse trees
    max_height = None # maxmimum height of the formulas parse trees (derived from min_max_height)
    extraction_lambda_lcb = None # lambda parameter used to calculate within the boostrapping 
    extraction_patience = None # number of generations to tolerate without improvement before stopping the formula search iterations
    extraction_margin_frac_elements = None # fraction of elements to consider from the tails when calculating the margin
    maxfar = None # between 0 and 1, it controls the tolerance in terms of FAR, for a possible solution, on the amount of good traces mistaken as failure ones during formula extraction
    extraction_max_iter = None # maximum number of iterations to perform for formula extraction
    extraction_num_individuals = None # number of individuals to use for formula extraction
    extraction_mutpb = None # mutation probability for formula extraction
    extraction_crosspb = None # mutation probability for formula extraction
    minacc = None # minimum accuracy for formula extraction (failure trace and its augmentations)
    extraction_boostrap_samples = None # how many boostrap samples to consider
    worst_fitness_aggregation_weight = None # when aggregating them, 1=consider only the worst robustness; 0.5=equally consider the worst and best one
    extraction_operators = None # formula operators to consider for the extraction 
    extraction_max_good_witnesses = None # max number of good witnesses to consider during the extraction

    ### Parameters set and updated during the formula extraction process
    parser = None # Parser instance used for the formula extraction
    temp = None # used as a temporary variable to store and share data when doing calculations 
    units_for_pop_init = None # used to ensure, within the initial population generation process, that there is at least one formula per failure unit 
    fail_traces_training = None # Torch tensor views on the training partition of fail_traces_all_concat
    fail_traces_all_concat = None # Torch tensor for failure traces (concatenation of training and early-stopping partitions)
    good_witnesses_training = None # training set of good traning traces used to calculate the fitnesses
    good_witnesses_early_stopping = [] # set of good training traces used for the early stopping procedure
    num_good_witnesses_early_stopping = None # how many good witnesses to sample in order to compose the set of early stopping good witnesses 
    num_failures_early_stopping = None # how many augmented failure to sample in order to compose the set of early stopping failure traces (the original one stays in both sets)
    start_paddings_good = None # index on which the padding starts on the temporal dimension (good traces, training)
    start_paddings_early_stop = None # index on which the padding starts on the temporal dimension (good traces, early stopping)
    formula_unit_map_failure_overall_accuracy = None # dictionary to save formula results with respect to the failure trace and its augmentations (both training and early stopping), accuracy
    formula_unit_map_failure_training_robustness = None # dictionary to save formula results with respect to the failure trace and its augmentations (training), robustness
    formula_unit_map_failure_early_stopping_robustness = None  # # dictionary to save formula results with respect to the failure trace and its augmentations (early stopping), robustness
    formula_unit_map_non_working_on_original_trace = None # dictionary to save formula results with respect to the failure trace and its augmentations, check on original trace 
    formula_unit_map_early_stopping_good_witnesses_score = None # dictionary to save formula results with respect to the early stopping good witnesses, robustness
    formula_unit_map_training_good_witnesses_score = None  # dictionary to save formula results with respect to the training good witnesses, robustness
    formula_unit_map_overall_far = None # dictionary to save formula results with respect to both the training and the early stopping good witnesses, far 
    training_good_witnesses_all_serial_numbers = None # the original serial number associated to each training good witness
    early_stopping_good_witnesses_all_serial_numbers = None # the original serial number associated to each early stopping good witness
    num_recycled = None # to keep track of the number of times the maps have saved computation time, just out of curiosity
    fitness_aggregation_mode = None # how to aggregate the good and bad margins provided by a formula 
    extraction_bootstrap_seed = None # fixed seed used for bootstrap sampling during one extraction run

    # Definition of the grammar for pure past STL formulas, used by the Lark AST parser
    stl_grammar = """

                    ?start: formula
                          | batman
            
                    ?batman: "BATMAN" "(" formula ("," formula)* ")"    -> batman
                        
                    ?formula: comparison
                            | "not" formula                   -> not_
                            | formula "and" formula           -> and_
                            | formula "or" formula            -> or_
                            | formula "->" formula            -> implies
                            | "historically" formula          -> historically
                            | "once" formula                  -> once
                            | "yesterday" formula             -> yesterday
                            | formula "since" formula         -> since
                            | "historically" "[" range "]" formula  -> bounded_historically
                            | "once" "[" range "]" formula          -> bounded_once
                            | formula "since" "[" range "]" formula -> bounded_since
                            | "(" formula ")"
                
                    ?comparison: variable comparator value    -> comparison
                               | variable comparator variable -> comparison
                
                    ?variable: CNAME                          -> var
                
                    ?value: SIGNED_NUMBER                     -> number
                
                    ?comparator: ">="
                
                    range: SIGNED_NUMBER ":" SIGNED_NUMBER
                
                    %import common.CNAME                      // Variable names
                    %import common.SIGNED_NUMBER              // Signed numbers for comparisons and ranges
                    %import common.WS_INLINE
                
                    %ignore WS_INLINE
                """
    



    ################################################### Definition of the subclassses: STLTransformer and Formula ###################################################
    
    # AST Transformer to build the tree structure from a string representing a ppSTL formula
    class STLTransformer(Transformer):

        time_chunk_remainder = None
        
        def __init__(self):
            super().__init__()
            self.precomputed_mask_left = None
            self.precomputed_mask_right = None
            self.precomputed_last_chunk_mask_left = None
            self.precomputed_last_chunk_mask_right = None
            self._since_masks_device = None
            self._since_masks_remainder = None

        def _ensure_since_masks(self, traces_data):
            runtime_device = traces_data.device
            time_chunk_remainder = traces_data.size(1) % gpu_chunk_size_time
            if (
                self.precomputed_mask_left is None
                or self.precomputed_mask_right is None
                or self.precomputed_last_chunk_mask_left is None
                or self.precomputed_last_chunk_mask_right is None
                or self._since_masks_device != runtime_device
                or self._since_masks_remainder != time_chunk_remainder
            ):
                self.precomputed_mask_left = torch.ones((gpu_chunk_size_time, gpu_chunk_size_time), device=runtime_device)
                self.precomputed_mask_left.triu_(diagonal=1)
                self.precomputed_mask_left = self.precomputed_mask_left.bool().unsqueeze_(0)

                self.precomputed_mask_right = torch.ones((gpu_chunk_size_time, gpu_chunk_size_time), device=runtime_device)
                self.precomputed_mask_right.triu_(diagonal=0)
                self.precomputed_mask_right = self.precomputed_mask_right.bool().unsqueeze_(0)

                self.precomputed_last_chunk_mask_left = torch.ones((time_chunk_remainder, time_chunk_remainder), device=runtime_device)
                self.precomputed_last_chunk_mask_left.triu_(diagonal=1)
                self.precomputed_last_chunk_mask_left = self.precomputed_last_chunk_mask_left.bool().unsqueeze_(0)

                self.precomputed_last_chunk_mask_right = torch.ones((time_chunk_remainder, time_chunk_remainder), device=runtime_device)
                self.precomputed_last_chunk_mask_right.triu_(diagonal=0)
                self.precomputed_last_chunk_mask_right = self.precomputed_last_chunk_mask_right.bool().unsqueeze_(0)

                self._since_masks_device = runtime_device
                self._since_masks_remainder = time_chunk_remainder

        
        def _batman_assert(self, tensor_result):
            """Helper function to verify dtype before returning."""
            assert tensor_result.dtype == torch_float_precision
            return tensor_result


        def batman(self, items):
            # items is a list of numpy arrays resulting from formula evaluations (robustnesses)
            # Returns a numpy array containing these arrays, of shape (n_formulas x n_traces x length_traces)
            def process(traces_data):
                self._ensure_since_masks(traces_data)
                
                chunks = torch.split(traces_data, gpu_chunk_size_instances, dim=0)
                formula_results = []
                for item in items:
                    item_chunk_outputs = [item(chunk) for chunk in chunks]
                    concatenated = torch.cat(item_chunk_outputs, dim=0)
                    formula_results.append(concatenated)
                stacked_result = torch.stack(formula_results)
                return self._batman_assert(stacked_result)
            return process

        
        def var(self, items):
            return lambda: str(items[0])
    
        def number(self, items):
            return lambda: float(items[0])
    
        def comparison(self, items):
            def func(traces_data):
                left, op, right = items
                signal_left = EXTRACT_STL.signal_columns.index(left())
                signal_left_tensor = traces_data[:, :, signal_left]
                right_value = right()
                if isinstance(right_value, str):
                    signal_right = EXTRACT_STL.signal_columns.index(right_value)
                    signal_right_tensor = traces_data[:, :, signal_right]
                    return (signal_left_tensor - signal_right_tensor).to(torch_float_precision)
                elif isinstance(right_value, float):
                    return (signal_left_tensor - right_value).to(torch_float_precision)
                else:
                    raise ValueError("Unexpected leaf")
            return func
    

        def not_(self, items):
            # rho(not(phi),w,t) = -rho(phi,w,t)
            return lambda traces_data: items[0](traces_data).neg_() 

        def and_(self, items):
            # rho(phi and psi,w,t) = min(rho(phi,w,t),rho(psi,w,t))
            return lambda traces_data: torch.minimum(items[0](traces_data), items[1](traces_data))
    
        def or_(self, items):
            # rho(phi or psi,w,t) = max(rho(phi,w,t),rho(psi,w,t))
            return lambda traces_data: torch.maximum(items[0](traces_data), items[1](traces_data))
        
        def implies(self, items):
            # rho(phi -> psi,w,t) = max(-rho(phi,w,t),rho(psi,w,t))
            return lambda traces_data: torch.maximum(-items[0](traces_data), items[1](traces_data))


        @staticmethod
        @torch.jit.script
        def chunked_cummax(robustness_values: Tensor, gpu_chunk_size_time: int) -> Tensor:
            num_traces, length = robustness_values.size()
            result = torch.empty_like(robustness_values)
            global_max: Optional[Tensor] = None
            for start in range(0, length, gpu_chunk_size_time):
                end = start + gpu_chunk_size_time if start + gpu_chunk_size_time < length else length
                chunk = robustness_values[:, start:end]
                chunk_cummax = torch.cummax(chunk, dim=1)[0]
                if global_max is not None:
                    # Broadcasting happens automatically without calling expand explicitly.
                    chunk_cummax = torch.maximum(chunk_cummax, global_max)
                result[:, start:end] = chunk_cummax
                global_max = chunk_cummax[:, -1].unsqueeze(1)
            return result
        
        def once(self, items):
            # rho(once phi,w,t) = max_{t' in [0,t]} rho(phi,w,t')
            # This version uses the chunked cummax function compiled with TorchScript.
            def func(traces_data):
                robustness_values = items[0](traces_data)
                # If gpu_chunk_size_time exceeds the length, this loop will run only once.
                # Still, TorchScript will handle it more efficiently than a Python loop.
                return self.chunked_cummax(robustness_values, gpu_chunk_size_time)
            return func

        def yesterday(self, items):
            # Strong previous: rho(Y phi,w,0) = -inf and
            # rho(Y phi,w,t) = rho(phi,w,t-1) for t > 0.
            def func(traces_data):
                robustness_values = items[0](traces_data)
                initial_value = torch.full_like(robustness_values[:, :1], -torch.inf)
                return torch.cat((initial_value, robustness_values[:, :-1]), dim=1)
            return func


        @staticmethod
        @torch.jit.script
        def chunked_cummin(robustness_values: Tensor, gpu_chunk_size_time: int) -> Tensor:
            num_traces, length = robustness_values.size()
            result = torch.empty_like(robustness_values)
            global_min: Optional[Tensor] = None
            for start in range(0, length, gpu_chunk_size_time):
                end = start + gpu_chunk_size_time if start + gpu_chunk_size_time < length else length
                chunk = robustness_values[:, start:end]
                chunk_cummin = torch.cummin(chunk, dim=1)[0]
                if global_min is not None:
                    # Broadcasting happens automatically without calling expand explicitly.
                    chunk_cummin = torch.minimum(chunk_cummin, global_min)
                result[:, start:end] = chunk_cummin
                global_min = chunk_cummin[:, -1].unsqueeze(1)
            return result
        
        def historically(self, items):
            # rho(historically phi,w,t) = min_{t' in [0,t]} rho(phi,w,t')
            # This version uses the chunked cummax function compiled with TorchScript.
            def func(traces_data):
                robustness_values = items[0](traces_data)
                # If gpu_chunk_size_time exceeds the length, this loop will run only once.
                # Still, TorchScript will handle it more efficiently than a Python loop.
                return self.chunked_cummin(robustness_values, gpu_chunk_size_time)
            return func

        @staticmethod
        @torch.jit.script
        def chunked_since(left_val: Tensor, right_val: Tensor, gpu_chunk_size_time: int, precomputed_mask_left: Tensor, precomputed_mask_right: Tensor, precomputed_last_chunk_mask_left: Tensor, precomputed_last_chunk_mask_right: Tensor) -> Tensor:
            device = left_val.device
            num_traces, T = left_val.shape
            result = torch.empty_like(left_val)
            # This variable will hold the current candidate value f(t) computed so far.
            # Its update follows:
            #   f(0) = right_val[0]
            #   f(t) = max( min(f(t-1), left_val[t]), right_val[t] )
            current_candidate: Optional[Tensor] = None
            
            for start in range(0, T, gpu_chunk_size_time):
                end = start + gpu_chunk_size_time if start + gpu_chunk_size_time < T else T
                left_chunk = left_val[:, start:end]
                right_chunk = right_val[:, start:end]
                L = left_chunk.size(1)
                if L == gpu_chunk_size_time:
                    mask_left = precomputed_mask_left
                    mask_right = precomputed_mask_right
                else:
                    mask_left = precomputed_last_chunk_mask_left
                    mask_right = precomputed_last_chunk_mask_right
                # Process left operand:                                
                rolled_left = torch.roll(left_chunk, shifts=-1, dims=1)
                rolled_left = (  # shape (500,300,300)
                     rolled_left.unsqueeze(2)     # (500,300,1)
                     .expand(-1, -1, rolled_left.size(-1))         # (500,300,300)  zero‑copy view 
                     .permute(0,2,1)              # (500,300,300), axes swapped
                     .flip(dims=[-1])             # (500,300,300), last‑dim reversed
                )
                mask_left = (  # same shape, built from mask2d
                    mask_left         # (1,300,300)
                     .expand(rolled_left.size(0), -1, -1)         # (500,300,300)  zero‑copy view 
                     .permute(0,2,1)              # (500,300,300)
                     .flip(dims=[-1])             # (500,300,300)
                )
                rolled_left.masked_fill_(~mask_left, torch.inf)
                cumulative_min_left, _ = torch.cummin(rolled_left, dim=2)
                # Process right operand:
                right_chunk = (  # shape (500,300,300)
                     right_chunk.unsqueeze(2)     # (500,300,1)
                     .expand(-1, -1, right_chunk.size(-1))         # (500,300,300)  zero‑copy view 
                     .permute(0,2,1)              # (500,300,300), axes swapped
                     .flip(dims=[-1])             # (500,300,300), last‑dim reversed
                )
                mask_right = (  # same shape, built from mask2d
                    mask_right         # (1,300,300)
                     .expand(right_chunk.size(0), -1, -1)         # (500,300,300)  zero‑copy view
                     .permute(0,2,1)              # (500,300,300)
                     .flip(dims=[-1])             # (500,300,300)
                )
                right_chunk.masked_fill_(~mask_right, -torch.inf)
                # Compute candidate values for the current chunk:
                temp = right_chunk.clamp_(max=cumulative_min_left) # minimum
                f_chunk, _ = torch.max(temp, dim=-1) # it contains the result (num_traces, traces_length) of the SINCE just within the chunk, without accounting for the previous chunks
                # Merge with candidate propagated from previous chunks:
                if current_candidate is not None:
                    cum_min_chunk, _ = torch.cummin(left_chunk, dim=1) # cumulative minimum of phi, in this chunk, for a formula "phi SINCE psi"
                    boundary_candidate = torch.minimum(current_candidate.expand_as(cum_min_chunk), cum_min_chunk) # the cumulative minimum may be superseded by a smaller value coming from the previous chunks
                    f_chunk = torch.maximum(f_chunk, boundary_candidate) # the final value is the maximum between the SINCE calculated in this chunk, and the one calculated also considering the previous chunks
                result[:, start:end] = f_chunk
                current_candidate = f_chunk[:, -1].unsqueeze(1) # the candidate which is propagated is, for each trace, the last value over the temporal dimension
            return result
 
        def since(self, items):
            # rho(phi since psi, w, t) = max_{t' in [0,t]}(min(rho(psi, w, t'), min_{t'' in (t', t]} rho(phi, w, t'')))
            # items is expected to be a tuple (left, right), where each is a callable
            # that accepts traces_data and returns a tensor of shape (num_traces, T)
            def func(traces_data):
                left, right = items
                left_val = left(traces_data)
                right_val = right(traces_data)
                # gpu_chunk_size_time should be defined in your environment or passed accordingly.
                return self.chunked_since(left_val, right_val, gpu_chunk_size_time, self.precomputed_mask_left, self.precomputed_mask_right, self.precomputed_last_chunk_mask_left, self.precomputed_last_chunk_mask_right)                
            return func


        
        @staticmethod
        @torch.jit.script
        def chunked_bounded_once(phi_val: Tensor, a: int, b: int, gpu_chunk_size_time: int) -> Tensor:
            # a and b are integers >= 0
            num_traces = phi_val.size(0)
            num_time_points = phi_val.size(1)
            device = phi_val.device
            index_dtype = torch.int64
            if phi_val.dtype == torch.float16:
                index_dtype = torch.int16
            elif phi_val.dtype == torch.float32:
                index_dtype = torch.int32
            elif phi_val.dtype == torch.float64:
                index_dtype = torch.int64
    
            # Replace NaNs with -∞.
            phi_val = torch.where(torch.isnan(phi_val), torch.full_like(phi_val, -torch.inf), phi_val)
            # Preallocate result tensor.
            result = torch.empty_like(phi_val)
    
            s: int = 0
            while s < num_time_points:
                e: int = s + gpu_chunk_size_time
                if e > num_time_points:
                    e = num_time_points
                # Global time indices for the current chunk.
                t_chunk = torch.arange(s, e, device=device, dtype=index_dtype)  # shape: (chunk_length,)
                lower_bounds = (t_chunk - b).clamp_(min=0)
                upper_bounds = t_chunk - a  # may be negative when t < a
                valid = upper_bounds >= 0
    
                if valid.any():
                    union_start_tensor = lower_bounds.masked_select(valid).min()
                    union_end_tensor = upper_bounds.masked_select(valid).max()
                    union_start: int = int(union_start_tensor.item())
                    union_end: int = int(union_end_tensor.item())
                    
                    candidate_indices = torch.arange(union_start, union_end + 1, device=device, dtype=index_dtype)  # shape: (L,)
                    t_lower = (t_chunk - b).unsqueeze(1)  # (chunk_length, 1)
                    t_upper = (t_chunk - a).unsqueeze(1)    # (chunk_length, 1)

                    cand = candidate_indices.unsqueeze(0)  # (1, L)
                    mask = (cand >= t_lower) & (cand <= t_upper)  # (chunk_length, L)
    
                    segment = phi_val[:, union_start:union_end + 1]  # (num_traces, L)
                    segment_expanded = segment.unsqueeze(1).expand(num_traces, t_chunk.size(0), segment.size(1))
                    mask_expanded = mask.unsqueeze(0)  # (1, chunk_length, L)
                    masked_segment = segment_expanded.masked_fill(~mask_expanded, -torch.inf)
                    chunk_result, _ = torch.max(masked_segment, dim=2)  # (num_traces, chunk_length)
    
                    result[:, s:e] = chunk_result
                else:
                    result[:, s:e] = -torch.inf
                s += gpu_chunk_size_time
            return result

        def bounded_once(self, items):
            # items is expected to be a tuple (bounds, phi)
            #   bounds is a tuple (a, b) with integer offsets.
            #   phi is a callable returning a tensor of shape (num_traces, num_time_points).
            def func(traces_data):
                bounds, phi = items
                a, b = bounds  # assuming these are ints.
                phi_val = phi(traces_data)
                # Assume gpu_chunk_size_time is defined in your environment.
                return self.chunked_bounded_once(phi_val, a, b, gpu_chunk_size_time)
            return func


        
        @staticmethod
        @torch.jit.script
        def chunked_bounded_historically(phi_val: Tensor, a: int, b: int, gpu_chunk_size_time: int) -> Tensor:
            # a and b are integers >= 0
            # Get dimensions.
            num_traces = phi_val.size(0)
            num_time_points = phi_val.size(1)
            device = phi_val.device
            index_dtype = torch.int64
            if phi_val.dtype == torch.float16:
                index_dtype = torch.int16
            elif phi_val.dtype == torch.float32:
                index_dtype = torch.int32
            elif phi_val.dtype == torch.float64:
                index_dtype = torch.int64
    
            # Replace NaNs with +∞.
            phi_val = torch.where(torch.isnan(phi_val), torch.full_like(phi_val, torch.inf), phi_val)
            # Preallocate result tensor.
            result = torch.empty_like(phi_val)
    
            s: int = 0
            while s < num_time_points:
                e: int = s + gpu_chunk_size_time
                if e > num_time_points:
                    e = num_time_points
                # Global time indices for the current chunk.
                t_chunk = torch.arange(s, e, device=device, dtype=index_dtype)  # shape: (chunk_length,)
                # Compute window bounds.
                lower_bounds = (t_chunk - b).clamp(min=0)
                upper_bounds = t_chunk - a  # may be negative if t < a
                valid = upper_bounds >= 0
    
                if valid.any():
                    # Compute union_start and union_end using masked_select.
                    union_start_tensor = lower_bounds.masked_select(valid).min()
                    union_end_tensor = upper_bounds.masked_select(valid).max()
                    union_start: int = int(union_start_tensor.item())
                    union_end: int = int(union_end_tensor.item())
    
                    # Candidate indices covering the union.
                    candidate_indices = torch.arange(union_start, union_end + 1, device=device, dtype=index_dtype)  # shape: (L,)
                    # Build mask for each t in the chunk.
                    t_lower = (t_chunk - b).unsqueeze(1)  # shape: (chunk_length, 1)
                    t_upper = (t_chunk - a).unsqueeze(1)    # shape: (chunk_length, 1)
                    cand = candidate_indices.unsqueeze(0)  # shape: (1, L)
                    mask = (cand >= t_lower) & (cand <= t_upper)  # shape: (chunk_length, L)
                    
                    # Extract the segment from phi_val.
                    segment = phi_val[:, union_start:union_end + 1]  # shape: (num_traces, L)
                    segment_expanded = segment.unsqueeze(1).expand(num_traces, t_chunk.size(0), segment.size(1))
                    mask_expanded = mask.unsqueeze(0)  # shape: (1, chunk_length, L)
                    # Set values outside the valid window to +∞.
                    masked_segment = segment_expanded.masked_fill(~mask_expanded, torch.inf)
                    # Compute minimum over candidate indices.
                    chunk_result, _ = torch.min(masked_segment, dim=2)  # shape: (num_traces, chunk_length)
                    
                    result[:, s:e] = chunk_result
                else:
                    # No valid indices: assign +∞.
                    fill_tensor = torch.full((num_traces, e - s), torch.inf, device=device)
                    result[:, s:e] = fill_tensor
                s += gpu_chunk_size_time
            return result
    
        def bounded_historically(self, items):
            # items is expected to be a tuple (bounds, phi), where:
            #   bounds is a tuple (a, b) with integer offsets,
            #   phi is a callable that returns a tensor of shape (num_traces, num_time_points)
            def func(traces_data):
                bounds, phi = items
                a, b = bounds  # assuming these are ints.
                phi_val = phi(traces_data)
                # Assume gpu_chunk_size_time is defined in your environment.
                return self.chunked_bounded_historically(phi_val, a, b, gpu_chunk_size_time)
            return func
        

        @staticmethod
        @torch.jit.script
        def bounded_since_helper(left: Tensor, right: Tensor, a: int, b: int, gpu_chunk_size_time: int) -> Tensor:
            # mini_gpu_chunk_size_time is set equal to gpu_chunk_size_time
            mini_gpu_chunk_size_time: int = gpu_chunk_size_time
            num_trajectories: int = left.size(0)
            T: int = left.size(1)
            device = left.device
            index_dtype = torch.int64
            if left.dtype == torch.float16:
                index_dtype = torch.int16
            elif left.dtype == torch.float32:
                index_dtype = torch.int32
            elif left.dtype == torch.float64:
                index_dtype = torch.int64
    
            # Global time indices.
            t_idx: Tensor = torch.arange(T, device=device, dtype=index_dtype)  # shape: (T,)
            valid_t_mask: Tensor = (t_idx - a) >= 0
            t_start_global: Tensor = (t_idx - b).clamp(min=0)
            t_end_global: Tensor = torch.min(t_idx - a, t_idx)
            valid_t_mask = valid_t_mask & (t_end_global >= t_start_global)
    
            # Initialize result with -∞.
            result: Tensor = torch.full_like(left, -torch.inf)
    
            s: int = 0
            while s < T:
                e: int = s + gpu_chunk_size_time
                if e > T:
                    e = T
                # effective_start = max(0, s - b)
                effective_start: int = s - b if s - b > 0 else 0
                sub_length: int = e - effective_start
    
                # Extract subchunks.
                left_chunk: Tensor = left[:, effective_start:e]    # (num_trajectories, sub_length)
                right_chunk: Tensor = right[:, effective_start:e]    # (num_trajectories, sub_length)
                sub_t: Tensor = torch.arange(effective_start, e, device=device, dtype=index_dtype)
                local_t: Tensor = sub_t - effective_start            # local indices: (sub_length,)
    
                # Allocate container for subchunk result.
                subchunk_result: Tensor = torch.empty((num_trajectories, sub_length), device=device)
    
                mini_start: int = 0
                while mini_start < sub_length:
                    mini_end: int = mini_start + mini_gpu_chunk_size_time
                    if mini_end > sub_length:
                        mini_end = sub_length
                    # Local time indices for this mini-chunk.
                    local_indices: Tensor = local_t[mini_start:mini_end]  # shape: (mini_chunk_length,)
    
                    # Compute local window boundaries.
                    # t_start_local = clamp(sub_t[mini_start:mini_end] - b, min=effective_start) - effective_start
                    t_sub = sub_t[mini_start:mini_end]
                    t_start_local: Tensor = torch.clamp(t_sub - b, min=effective_start) - effective_start
                    # t_end_local = min(sub_t[mini_start:mini_end] - a, sub_t[mini_start:mini_end]) - effective_start
                    t_end_local: Tensor = torch.min(t_sub - a, t_sub) - effective_start
    
                    # Build 3D grids for the mini-chunk.
                    mini_chunk_length: int = mini_end - mini_start
                    t_idx_t: Tensor = local_indices.view(1, mini_chunk_length, 1)  # shape (1, mini_chunk_length, 1)
                    t_idx_tprime: Tensor = local_t.view(1, 1, sub_length)           # shape (1, 1, sub_length)
    
                    mask_tprime_le_t: Tensor = t_idx_tprime <= t_idx_t  # (1, mini_chunk_length, sub_length)
                    mask_lower: Tensor = t_idx_tprime >= t_start_local.view(1, mini_chunk_length, 1)
                    mask_upper: Tensor = t_idx_tprime <= t_end_local.view(1, mini_chunk_length, 1)
                    mask_tprime_in_window: Tensor = mask_lower & mask_upper
                    mask_t_tprime: Tensor = mask_tprime_in_window & mask_tprime_le_t
    
                    # Expand left_chunk and right_chunk.
                    left_expanded: Tensor = left_chunk.unsqueeze(1).expand(num_trajectories, mini_chunk_length, sub_length)
                    right_expanded: Tensor = right_chunk.unsqueeze(1).expand(num_trajectories, mini_chunk_length, sub_length)
    
                    # For left, mask out entries where t′ > t.
                    left_expanded = left_expanded.masked_fill(~mask_tprime_le_t.expand_as(left_expanded), torch.inf)
    
                    # Compute cumulative minimum along the t′ axis.
                    left_expanded_rev: Tensor = torch.flip(left_expanded, dims=[2])
                    cumulative_min_rev: Tensor = torch.cummin(left_expanded_rev, dim=2)[0]
                    cumulative_min_left: Tensor = torch.flip(cumulative_min_rev, dims=[2])
                    cumulative_min_left = torch.roll(cumulative_min_left, shifts=-1, dims=2)
                    cumulative_min_left[:, :, -1] = torch.inf
    
                    # Compute elementwise minimum between right and cumulative min from left.
                    min_values: Tensor = torch.minimum(right_expanded, cumulative_min_left)
                    min_values = min_values.masked_fill(~mask_t_tprime.expand_as(min_values), -torch.inf)
    
                    # Maximum over t′ for each t in mini-chunk.
                    mini_result: Tensor = torch.max(min_values, dim=2)[0]  # (num_trajectories, mini_chunk_length)
    
                    subchunk_result[:, mini_start:mini_end] = mini_result
                    mini_start += mini_gpu_chunk_size_time
    
                local_offset: int = s - effective_start
                # Select the part of the subchunk corresponding to original indices.
                chunk_result: Tensor = subchunk_result[:, local_offset:]
                valid_chunk: Tensor = valid_t_mask[s:e].unsqueeze(0)
                result[:, s:e] = torch.where(valid_chunk, chunk_result, result[:, s:e])
                s += gpu_chunk_size_time
    
            return result

        def bounded_since(self, items):
            # items is expected to be a tuple: (phi, (a, b), psi)
            # phi and psi are callables returning a tensor (num_trajectories, T).
            # a, b are integer bounds.
            left = items[0]   # phi
            bounds = items[1] # (a, b)
            right = items[2]  # psi
            a, b = bounds
            # Return a lambda to defer execution.
            return lambda traces_data: self.bounded_since_helper(left(traces_data), right(traces_data), a, b, gpu_chunk_size_time)
        
            
        
        def range(self, items):
            left_bound = int(items[0].value)
            right_bound = int(items[1].value)
            assert left_bound >= 0 and right_bound >= 0, f"Temporal bounds must be nonnegative: [{left_bound}:{right_bound}]"
            assert left_bound <= right_bound, f"Temporal bounds must be ordered: [{left_bound}:{right_bound}]"
            return left_bound, right_bound
    
        def _eval(self, item):
            # Helper function to recursively evaluate an item
            if isinstance(item, Tree):
                return self.transform(item)  # Recursively transform the subtree
            else:
                return item  # Return already computed value



    
# Class to represent a ppSTL formula, onto which operations and modifications are performed during the lattice exploration
    class Formula:
        # Initialize class
        def __init__(self, max_trace_length, scaler, value: str, left_bound=None, right_bound=None, left_subformula=None, right_subformula=None, parent_formula=None):
            self.max_trace_length = max_trace_length
            self.value = value
            self.left_bound = left_bound
            self.right_bound = right_bound 
            self.left_subformula = left_subformula
            self.right_subformula = right_subformula
            self.parent_formula = parent_formula
            self.fail_unit = None
            self.scaler = scaler


            ################################## Compatibility rules 

            # for an operator, it gives the list of operators that cannot be parent/children of it
            self.nodes_incompatibility = {'once':['once'],
                                          'historically':['historically'],
                                          'yesterday':[],
                                          'since':[],
                                          'and':[],
                                          'or':[],
                                          '->':[],
                                          'not':['not']
                                         }

  
            ################################## This code is to filter out operators that we do not want to consider
            op_to_keys_mapping = {'and':'a', 'or':'o', 'imp':'i', 'not':'n', 'H':'H', 'O':'O', 'since':'S', 'bounds':'I'}

            def filter_list(operator, operations):
                filtered_operations = []
                for op in operations:
                    if 'remove_' in op.__name__:
                        filtered_operations.append(op)
                    elif 'add_' in op.__name__:
                        required_operator = op_to_keys_mapping[op.__name__.split('_')[1]]
                        requires_bounds = op.__name__.endswith('_bounded_from_zero')
                        if (required_operator in EXTRACT_STL.extraction_operators and (not requires_bounds or 'I' in EXTRACT_STL.extraction_operators)):
                            filtered_operations.append(op)
                    elif 'switch_' in op.__name__:
                        if operator == 'once' and 'switch_O_H' in op.__name__ and 'H' in EXTRACT_STL.extraction_operators:
                            filtered_operations.append(op)
                        elif operator == 'historically' and 'switch_O_H' in op.__name__ and 'O' in EXTRACT_STL.extraction_operators:
                            filtered_operations.append(op)
                        elif operator == 'and' and 'switch_and_impor' in op.__name__ and ('i' in EXTRACT_STL.extraction_operators or 'o' in EXTRACT_STL.extraction_operators):
                            filtered_operations.append(op)
                        elif (operator == 'or' or operator == '->') and 'switch_and_impor' in op.__name__ and 'a' in EXTRACT_STL.extraction_operators:
                            filtered_operations.append(op)
                    elif 'to_' in op.__name__:
                        if 'O_to_since' in op.__name__ and 'S' in EXTRACT_STL.extraction_operators:
                            filtered_operations.append(op)
                    else:
                        assert False
                return filtered_operations

            # perform_negation separately checks whether negation is enabled.


            ################################## Restriction and generalization rules 
        
            # Restrictions
            # O(phi) is more general than: O(phi) and psi, H(O(phi)), phi (when the current instant is included), H(phi), psi S phi, O[a,b](phi)
            # H(phi) is more general than: H(phi) and psi, possible removal of bounds 
            # phi S psi is more general than: (phi S psi) and tau, H(phi S psi), phi S[a,b] psi
            # phi and psi is more general than: (phi and psi) and tau, H(phi and psi)
            # phi or psi is more general than: phi and psi, (phi or psi) and tau, H(phi or psi), phi, psi
            # phi -> psi is more general than: phi and psi, (phi -> psi) and tau, H(phi -> psi), phi, not(psi)
            # a >= b is more general than: (a >= b) and tau, H(a >= b)
            # not(phi) is more general than: not(phi) and tau, H(not(phi))
            # Y(phi) is more general than: Y(phi) and tau, H(Y(phi))
            # Any compatible phi can also be restricted to H[0,b](phi).
        
            self.restrictions = {'once':filter_list('once', [self.add_and, self.add_H, self.add_H_bounded_from_zero, self.remove_O_H, self.switch_O_H, self.O_to_since, self.add_bounds]),
                                 'historically':filter_list('historically', [self.add_and, self.remove_bounds]),
                                 'since':filter_list('since', [self.add_and, self.add_H, self.add_H_bounded_from_zero, self.add_bounds]),
                                 'and':filter_list('and', [self.add_and, self.add_H, self.add_H_bounded_from_zero]),
                                 'or':filter_list('or', [self.switch_and_impor, self.add_and, self.add_H, self.add_H_bounded_from_zero, self.remove_and_or]),
                                 '->':filter_list('->', [self.switch_and_impor, self.add_and, self.add_H, self.add_H_bounded_from_zero, self.remove_imp]),
                                 '>=':filter_list('>=', [self.add_and, self.add_H, self.add_H_bounded_from_zero]),
                                 'not':filter_list('not', [self.add_and, self.add_H, self.add_H_bounded_from_zero]),
                                 'yesterday':filter_list('yesterday', [self.add_and, self.add_H, self.add_H_bounded_from_zero])
                                }
            

            # Generalizations
            # O(phi) is less general than: O(phi) or psi, psi -> O(phi), possible removal of bounds 
            # H(phi) is less general than: H(phi) or psi, psi -> H(phi), O(H(phi)), phi (when the current instant is included), O(phi), H[a,b](phi)
            # phi S psi is less general than: (phi S psi) or psi, psi -> (phi S psi), O(phi S psi), O(psi), possible removal of bounds 
            # phi and psi is less general than: (phi and psi) or tau, psi, phi, phi or psi, phi -> psi, tau -> (phi and psi), O(phi and psi)
            # phi or psi is less general than: (phi or psi) or tau, tau -> (phi or psi), O(phi or psi)
            # phi -> psi is less general than: (phi -> psi) or tau, tau -> (phi -> psi), O(phi -> psi)
            # a >= b is less general than: (a >= b) or tau, tau -> (a >= b), O(a >= b)
            # not(phi) is less general than: not(phi) or tau, tau-> not(phi), O(not(phi))
            # Y(phi) is less general than: Y(phi) or tau, tau -> Y(phi), O(Y(phi))
            # Any compatible phi can also be generalized to O[0,b](phi).
            
            self.generalizations = {'once':filter_list('once',[self.add_or, self.add_imp, self.remove_bounds]),
                                    'historically':filter_list('historically',[self.add_or, self.add_imp, self.add_O, self.add_O_bounded_from_zero, self.remove_O_H, self.switch_O_H, self.add_bounds]),
                                    'since':filter_list('since',[self.add_or, self.add_imp, self.add_O, self.add_O_bounded_from_zero, self.remove_since, self.remove_bounds]),
                                    'and':filter_list('and',[self.add_or, self.remove_and_or, self.switch_and_impor, self.add_imp, self.add_O, self.add_O_bounded_from_zero]),
                                    'or':filter_list('or',[self.add_or, self.add_imp, self.add_O, self.add_O_bounded_from_zero]),
                                    '->':filter_list('->',[self.add_or, self.add_imp, self.add_O, self.add_O_bounded_from_zero]),
                                    '>=':filter_list('>=',[self.add_or, self.add_imp, self.add_O, self.add_O_bounded_from_zero]),
                                    'not':filter_list('not',[self.add_or, self.add_imp, self.add_O, self.add_O_bounded_from_zero]),
                                    'yesterday':filter_list('yesterday',[self.add_or, self.add_imp, self.add_O, self.add_O_bounded_from_zero])
                                   }
    
        # Generate string version of a formula
        def __str__(self):
            if self.left_subformula is None and self.right_subformula is None: # leaves
                return self.value 
            elif self.left_subformula is not None and self.right_subformula is None: # unary operators
                bounds = ""
                if self.left_bound is not None:
                    bounds = "[" + str(self.left_bound) + ":" + str(self.right_bound) + "]"
                return self.value + bounds + "(" + str(self.left_subformula) + ")" 
            else:
                # binary operators
                bounds = ""
                if self.left_bound is not None: 
                    bounds = "[" + str(self.left_bound) + ":" + str(self.right_bound) + "]"
                if self.value != '>=':
                    return "(" + str(self.left_subformula) + ") " + self.value + bounds + " (" + str(self.right_subformula) + ")" 
                else:
                    return str(self.left_subformula) + " " + self.value + bounds + " " + str(self.right_subformula) 


        # Generate string version of a formula (denormalized)
        def get_denormalized_formula(self):
            if self.value == '>=':
                # then it leads to two leaves
                colname = self.left_subformula 
                rightval = str(self.right_subformula)
                if is_number(rightval):
                    col_idx = self.scaler.get_feature_names_out().index(colname)
                    norm_val = float(rightval)
                    denorm_val = str(norm_val*self.scaler.data_range_[col_idx] + self.scaler.data_min_[col_idx])
                    rightval = denorm_val
                return str(colname) + " >= " + str(rightval)
            else:
                if self.left_subformula is not None and self.right_subformula is None: # unary operators
                    bounds = ""
                    if self.left_bound is not None:
                        bounds = "[" + str(self.left_bound) + ":" + str(self.right_bound) + "]"
                    return self.value + bounds + "(" + self.left_subformula.get_denormalized_formula() + ")" 
                else:
                    bounds = ""
                    if self.left_bound is not None: # binary operators
                        bounds = "[" + str(self.left_bound) + ":" + str(self.right_bound) + "]"
                    if self.value != '>=':
                        return "(" + self.left_subformula.get_denormalized_formula() + ") " + self.value + bounds + " (" + self.right_subformula.get_denormalized_formula() + ")" 
                    else:
                        return self.left_subformula.get_denormalized_formula() + " " + self.value + bounds + " " + self.right_subformula.get_denormalized_formula()             


        # This tells true if there is something to optimize within a formula
        def something_to_optimize(self):
            if self.value == '>=':
                # then it leads to two leaves
                rightval = str(self.right_subformula)
                if is_number(rightval):
                    return True
                else:
                    return False
            elif self.left_bound is not None:
                return True
            else:
                if self.right_subformula is None:
                    return self.left_subformula.something_to_optimize()
                else:
                    return self.left_subformula.something_to_optimize() or self.right_subformula.something_to_optimize()                         

        
        # Calculate height of a formula
        def get_height(self):
            if isinstance(self.left_subformula, str) and isinstance(self.right_subformula, str): 
                return 1
            elif self.right_subformula is None:
                return 1 + self.left_subformula.get_height()
            else:
                return 1 + max(self.left_subformula.get_height(), self.right_subformula.get_height())

        
        
        # Get the reference to a random subformula within a formula (it can be the formula itself), possibly avoiding to choose the root operators passed as input
        # this procedure is essentially used to get a crossover point within a formula, i.e., an internal node
        # leaves are never chosen 
        def get_random_nonleaf_subformula(self, no_ok_operators=[]):
            ref_candidate_subformulas = []

            def traverse_formula(current_formula):
                if current_formula.value != '>=':
                    if current_formula.value not in no_ok_operators:
                        ref_candidate_subformulas.append(current_formula)
                    traverse_formula(current_formula.left_subformula)
                    if current_formula.right_subformula is not None:
                        traverse_formula(current_formula.right_subformula)
                else:
                    # '>=' nodes are always compatible when performing a crossover
                    ref_candidate_subformulas.append(current_formula)

            traverse_formula(self)

            if len(ref_candidate_subformulas) >= 1:
                return random.sample(ref_candidate_subformulas,1)[0]
            else:
                return None
            
            

        
        # Get the references to the nodes with constants or temporal bounds
        def get_numerical_parameters_references(self):
            float_values_refs = [] # to be accessed with float(el.right_subformula)
            bounds_refs = [] # to be accessed with el.left_bound and el.right_bound
        
            def traverse_formula(current_formula):
                if current_formula.value == '>=':
                    # it is a leaf
                    try:
                        float(current_formula.right_subformula)
                        float_values_refs.append(current_formula)
                    except ValueError:
                        pass 
                else:
                    if current_formula.left_bound is not None:
                        assert current_formula.right_bound is not None
                        bounds_refs.append(current_formula)
                    traverse_formula(current_formula.left_subformula)
                    if current_formula.right_subformula is not None:
                        traverse_formula(current_formula.right_subformula)
        
            traverse_formula(self)
            return float_values_refs, bounds_refs



        # Get the references to a subformula that has a sensor column which stays on the left or right hand of a ">=", or a constant which stays on the right hand of a ">="
        # This method is used to determine which elements within a formula can be swapped with another sensor
        def get_sensor_change_candidates(self):
            change_candidates_refs = [] 
        
            def traverse_formula(current_formula):
                if current_formula.value == '>=':
                    # it is a leaf
                    change_candidates_refs.append(current_formula)
                else:
                    traverse_formula(current_formula.left_subformula)
                    if current_formula.right_subformula is not None:
                        traverse_formula(current_formula.right_subformula)
        
            traverse_formula(self)
            return change_candidates_refs



        def check_formula_consistency(self, reference_max_trace_length, reference_fail_unit) -> Tuple[bool, Optional[str]]:
            """
            Returns a tuple (is_consistent, reason) for the tree rooted at `self`.

            Invariants checked:
              - All nodes share the same max_trace_length and fail_unit (match the references).
              - Parent/child back-pointers are symmetric.
              - Operator arity is respected (unary vs binary).
              - Bounds (left_bound/right_bound) are either both None, or valid integers within range,
                and only present on bounded temporal ops: {'once','historically','since'}.
              - '>=' leaves: left is not numeric; right is either a sensor or numeric in [0,1].
              - The outermost node, on which the procedure is called, is the unique root (parent=None) and every node
                climbs to this root via parent pointers.
            """
            TEMPORAL_OPS = {'once', 'historically', 'since'}
            UNARY_OPS = {'not', 'once', 'historically', 'yesterday'}
            BINARY_OPS = {'and', 'or', '->', 'since'}
            LEAF_OPS = {'>='}

            def _success() -> Tuple[bool, Optional[str]]:
                return True, None

            def _failure(msg: str) -> Tuple[bool, Optional[str]]:
                return False, msg

            def _is_number_str(s: str) -> bool:
                try:
                    float(s)
                    return True
                except Exception:
                    return False

            def _check_bounds(node) -> Tuple[bool, Optional[str]]:
                lb, rb = node.left_bound, node.right_bound
                if node.value in TEMPORAL_OPS:
                    if (lb is None) != (rb is None):
                        return _failure(f"Temporal operator '{node.value}' must define both bounds or none")
                    if lb is None and rb is None:
                        return _success()
                    if not (isinstance(lb, int) and isinstance(rb, int)):
                        if not (isinstance(lb, (int, float)) and float(lb).is_integer() and
                                isinstance(rb, (int, float)) and float(rb).is_integer()):
                            return _failure(f"Temporal operator '{node.value}' must use integer bounds")
                        lb = int(lb)
                        rb = int(rb)
                    if lb > rb:
                        return _failure(f"Temporal bounds are not ordered for '{node.value}' ({lb} > {rb})")
                    if not (0 <= lb <= node.max_trace_length - 1 and 0 <= rb <= node.max_trace_length - 1):
                        return _failure(
                            f"Temporal bounds for '{node.value}' must lie in [0, {node.max_trace_length - 1}]"
                        )
                    return _success()
                if node.left_bound is None and node.right_bound is None:
                    return _success()
                return _failure(f"Non-temporal operator '{node.value}' cannot have temporal bounds")

            def _check_leaf_ge(node) -> Tuple[bool, Optional[str]]:
                L = node.left_subformula
                R = node.right_subformula
                if L is None or R is None:
                    return _failure("'>=' leaves require both operands")
                Ls, Rs = str(L), str(R)
                if Ls == Rs:
                    return _failure("'>=' leaf cannot compare the same operand on both sides")
                if _is_number_str(Ls):
                    return _failure("Left operand of '>=' leaf must be a sensor/identifier")
                elif not str(Ls) in EXTRACT_STL.signal_columns:
                    return _failure("Left operand of '>=' is not referring to a known sensor column")
                if _is_number_str(Rs):
                    val = float(Rs)
                    if not (0.0 <= val <= 1.0):
                        return _failure("Right operand of '>=' leaf must be in the normalized range [0, 1]")
                elif not str(Rs) in EXTRACT_STL.signal_columns:
                    return _failure("Right operand of '>=' is not referring to a known sensor column")
                return _success()

            def _check_node(node) -> Tuple[bool, Optional[str]]:
                if node.max_trace_length != reference_max_trace_length:
                    return _failure(
                        f"Node '{node.value}' has max_trace_length {node.max_trace_length} != {reference_max_trace_length}"
                    )
                if node.fail_unit != reference_fail_unit:
                    return _failure(
                        f"Node '{node.value}' has fail_unit '{node.fail_unit}' != '{reference_fail_unit}'"
                    )

                v = node.value

                if v not in TEMPORAL_OPS and v not in UNARY_OPS and v not in BINARY_OPS and v not in LEAF_OPS:
                    return _failure(f"Unknown operator '{v}'")

                ok, reason = _check_bounds(node)
                if not ok:
                    return _failure(reason or f"Bounds check failed for node '{v}'")

                if v in LEAF_OPS:
                    ok, reason = _check_leaf_ge(node)
                    if not ok:
                        return _failure(reason)

                if v in UNARY_OPS:
                    if node.left_subformula is None:
                        return _failure(f"Unary operator '{v}' requires a left child")
                    if node.right_subformula is not None:
                        return _failure(f"Unary operator '{v}' must not define a right child")
                if v in BINARY_OPS:
                    if node.left_subformula is None or node.right_subformula is None:
                        return _failure(f"Binary operator '{v}' requires both left and right children")

                if v not in LEAF_OPS:
                    ls = node.left_subformula
                    rs = node.right_subformula
                    if isinstance(ls, type(self)):
                        if ls.parent_formula is not node:
                            return _failure(f"Left child of '{v}' does not reference its parent correctly")
                        ok, reason = _check_node(ls)
                        if not ok:
                            return _failure(f"In left subtree of '{v}': {reason}")
                    if isinstance(rs, type(self)):
                        if rs.parent_formula is not node:
                            return _failure(f"Right child of '{v}' does not reference its parent correctly")
                        ok, reason = _check_node(rs)
                        if not ok:
                            return _failure(f"In right subtree of '{v}': {reason}")

                return _success()

            def _iter_nodes(n):
                stack = [n]
                while stack:
                    cur = stack.pop()
                    if cur is None:
                        continue
                    yield cur
                    # push children that are real Formula nodes
                    if isinstance(cur.right_subformula, type(self)):
                        stack.append(cur.right_subformula)
                    if isinstance(cur.left_subformula, type(self)):
                        stack.append(cur.left_subformula)

            def _climb_root(n):
                while n is not None and n.parent_formula is not None:
                    n = n.parent_formula
                return n


            ##### root-only extra checks
            if self.get_height() > EXTRACT_STL.max_height:
                return _failure(
                    f"Formula height {self.get_height()} exceeds maximum {EXTRACT_STL.max_height}"
                )
            if self.parent_formula is not None:
                return _failure("Root node must not reference a parent")
            # unique root via parent pointers for all nodes
            for n in _iter_nodes(self):
                if _climb_root(n) is not self:
                    return _failure(
                        f"Node '{getattr(n, 'value', n)}' does not climb back to the root via parent pointers"
                    )
            ##### end of roo-only extra checks

            # full recursive structural & semantic checks
            return _check_node(self)

                    

        # when invoked over a formula, it sets all fail_units to the fail_unit provided as input
        def update_fail_unit(self, fail_unit_in):
            self.fail_unit = fail_unit_in
            if self.value != '>=':
                # it is an inner node, not a leaf
                if self.right_subformula is not None:
                    self.left_subformula.update_fail_unit(fail_unit_in)
                    self.right_subformula.update_fail_unit(fail_unit_in)
                else:
                    self.left_subformula.update_fail_unit(fail_unit_in)
                    



        
        ################################## Possible modifications to the formula 
        
        # IMPORTANT NOTE: here I assume that other_formula is a deepcopy of a formula, because I modify it in place
        # Also, here these modifications are always applied to the outermost element of a formula. This is why the new outermost node's parent is always None
        
        
        ######## ATEMPORAL 
    
        def perform_negation(self, other_formula=None):
            # phi <> not phi
            assert self.parent_formula is None, "These rewrites must be applied to the root."
            if 'n' in EXTRACT_STL.extraction_operators:
                if self.value != 'not':
                    temp =  EXTRACT_STL.Formula(self.max_trace_length, self.scaler, 'not', None, None, None, None, None)
                    temp.left_subformula = self
                    temp.fail_unit = self.fail_unit
                    temp.left_subformula.parent_formula = temp
                    return temp 
                else:
                    self.left_subformula.parent_formula = None
                    return self.left_subformula 
            else:
                return self
    
        def add_and(self, other_formula):
            # phi and psi < phi
            # phi and psi < psi
            assert self.parent_formula is None, "These rewrites must be applied to the root."
            temp =  EXTRACT_STL.Formula(self.max_trace_length, self.scaler, 'and', None, None, None, None, None)
            temp.left_subformula = self
            other_formula.update_fail_unit(self.fail_unit)
            temp.right_subformula = other_formula
            temp.fail_unit = self.fail_unit
            temp.left_subformula.parent_formula = temp
            temp.right_subformula.parent_formula = temp
            return temp
    
        def add_or(self, other_formula):
            # phi < phi or psi
            # psi < phi or psi
            assert self.parent_formula is None, "These rewrites must be applied to the root."
            temp =  EXTRACT_STL.Formula(self.max_trace_length, self.scaler, 'or', None, None, None, None, None)
            temp.left_subformula = self
            other_formula.update_fail_unit(self.fail_unit)
            temp.right_subformula = other_formula
            temp.fail_unit = self.fail_unit
            temp.left_subformula.parent_formula = temp
            temp.right_subformula.parent_formula = temp
            return temp    
    
        def remove_and_or(self, other_formula=None):
            # phi and psi < phi
            # phi and psi < psi
            # phi < phi or psi
            # psi < phi or psi
            assert self.parent_formula is None, "These rewrites must be applied to the root."
            assert self.value in ['and', 'or']
            if np.random.rand() > 0.5:
                self.left_subformula.parent_formula = None
                return self.left_subformula
            else:
                self.right_subformula.parent_formula = None
                return self.right_subformula
        
        def switch_and_impor(self, other_formula=None):
            # phi and psi < phi or psi
            assert self.parent_formula is None, "These rewrites must be applied to the root."
            assert self.value in ['and', 'or', '->']
            if self.value == 'and':
                if 'o' in EXTRACT_STL.extraction_operators and 'i' in EXTRACT_STL.extraction_operators:
                    if np.random.rand() > 0.5:
                        self.value = 'or'
                    else:
                        self.value = '->'
                elif 'o' in EXTRACT_STL.extraction_operators:
                    self.value = 'or'
                elif 'i' in EXTRACT_STL.extraction_operators:
                    self.value = '->'
            else:  
                self.value = 'and'
            return self
    
        def add_imp(self, other_formula):
            # phi < psi -> phi
            assert self.parent_formula is None, "These rewrites must be applied to the root."
            temp =  EXTRACT_STL.Formula(self.max_trace_length, self.scaler, '->', None, None, None, None, None)
            other_formula.update_fail_unit(self.fail_unit)
            temp.left_subformula = other_formula
            temp.right_subformula = self
            temp.fail_unit = self.fail_unit
            temp.left_subformula.parent_formula = temp
            temp.right_subformula.parent_formula = temp
            return temp        
    
        def remove_imp(self, other_formula=None):
            # phi < psi -> phi
            # not psi < psi -> phi
            assert self.parent_formula is None, "These rewrites must be applied to the root."
            assert self.value == '->'
            if 'n' not in EXTRACT_STL.extraction_operators:
                self.right_subformula.parent_formula = None
                return self.right_subformula
            if np.random.rand() > 0.5:
                self.right_subformula.parent_formula = None
                return self.right_subformula      
            else:
                self.left_subformula.parent_formula = None
                return self.left_subformula.perform_negation()
    
        
        ######## TEMPORAL 
        
        def add_H(self, other_formula=None):
            # H(phi) < phi
            assert self.parent_formula is None, "These rewrites must be applied to the root."
            assert self.value != 'historically'
            temp =  EXTRACT_STL.Formula(self.max_trace_length, self.scaler, 'historically', None, None, None, None, None)
            temp.left_subformula = self
            temp.fail_unit = self.fail_unit
            temp.left_subformula.parent_formula = temp
            return temp

        def add_H_bounded_from_zero(self, other_formula=None):
            # H[0,b](phi) < phi
            assert self.parent_formula is None, "These rewrites must be applied to the root."
            assert self.value != 'historically'
            right_bound = np.random.randint(0, self.max_trace_length)
            temp = EXTRACT_STL.Formula(self.max_trace_length, self.scaler, 'historically', 0, right_bound, None, None, None)
            temp.left_subformula = self
            temp.fail_unit = self.fail_unit
            temp.left_subformula.parent_formula = temp
            return temp
    
        def add_O(self, other_formula=None):
            # phi < O(phi)
            assert self.parent_formula is None, "These rewrites must be applied to the root."
            assert self.value != 'once'
            temp =  EXTRACT_STL.Formula(self.max_trace_length, self.scaler, 'once', None, None, None, None, None)
            temp.left_subformula = self
            temp.fail_unit = self.fail_unit
            temp.left_subformula.parent_formula = temp
            return temp

        def add_O_bounded_from_zero(self, other_formula=None):
            # phi < O[0,b](phi)
            assert self.parent_formula is None, "These rewrites must be applied to the root."
            assert self.value != 'once'
            right_bound = np.random.randint(0, self.max_trace_length)
            temp = EXTRACT_STL.Formula(self.max_trace_length, self.scaler, 'once', 0, right_bound, None, None, None)
            temp.left_subformula = self
            temp.fail_unit = self.fail_unit
            temp.left_subformula.parent_formula = temp
            return temp
    
        def remove_O_H(self, other_formula=None):
            # phi < O(phi), when O is unbounded or its interval starts at 0
            # H(phi) < phi, when H is unbounded or its interval starts at 0
            assert self.parent_formula is None, "These rewrites must be applied to the root."
            assert self.value in ['once', 'historically']
            assert self.left_bound is None or self.left_bound == 0
            self.left_subformula.parent_formula = None
            return self.left_subformula        
    
        def switch_O_H(self, other_formula=None):
            # H(phi) < O(phi), when unbounded or when the interval starts at 0
            assert self.parent_formula is None, "These rewrites must be applied to the root."
            assert self.value in ['once', 'historically']
            assert self.left_bound is None or self.left_bound == 0
            if self.value == 'once':
                self.value = 'historically'
            else:  
                self.value = 'once'
            return self
    
        def remove_since(self, other_formula=None):
            # phi S_I psi < O_I psi, preserving optional bounds I
            assert self.parent_formula is None, "These rewrites must be applied to the root."
            assert self.value == 'since'
            temp = EXTRACT_STL.Formula(
                self.max_trace_length,
                self.scaler,
                'once',
                self.left_bound,
                self.right_bound,
                None,
                None,
                None,
            )
            temp.left_subformula = self.right_subformula
            temp.fail_unit = self.fail_unit
            temp.left_subformula.parent_formula = temp
            return temp
    
        def O_to_since(self, other_formula):
            # phi S[a,b] psi < O[a,b] psi, preserving optional bounds
            assert self.parent_formula is None, "These rewrites must be applied to the root."
            assert self.value == 'once'
            temp = EXTRACT_STL.Formula(
                self.max_trace_length,
                self.scaler,
                'since',
                self.left_bound,
                self.right_bound,
                None,
                None,
                None,
            )
            other_formula.update_fail_unit(self.fail_unit)
            temp.left_subformula = other_formula
            temp.right_subformula = self.left_subformula
            temp.fail_unit = self.fail_unit
            temp.left_subformula.parent_formula = temp
            temp.right_subformula.parent_formula = temp
            return temp
    
        
        ######## BOUNDS
    
        def add_bounds(self, other_formula=None):
            # F bounded < F unbounded
            # G unbounded < G bounded
            # U bounded < U unbounded
            assert self.parent_formula is None, "These rewrites must be applied to the root."
            assert self.value in ['once', 'historically', 'since'] and self.left_bound is None and self.right_bound is None
            first_bound = np.random.randint(0, self.max_trace_length)
            second_bound = np.random.randint(0, self.max_trace_length)
            self.left_bound = min(first_bound, second_bound)
            self.right_bound = max(first_bound, second_bound)
            return self    
    
        def remove_bounds(self, other_formula=None):
            # F bounded < F unbounded
            # G unbounded < G bounded
            # U bounded < U unbounded
            assert self.parent_formula is None, "These rewrites must be applied to the root."
            assert self.value in ['once', 'historically', 'since'] and self.left_bound is not None and self.right_bound is not None
            self.left_bound = None
            self.right_bound = None
            return self  
    
    
    
    
        ################################## Restriction and generalization methods 
        

        def get_applicable_rewrites(self, direction):
            """Return the rewrites that are usable for the current formula state."""
            if direction == 'restriction':
                candidates = self.restrictions[self.value].copy()
            elif direction == 'generalization':
                candidates = self.generalizations[self.value].copy()
            else:
                raise ValueError(f"Unsupported rewrite direction: {direction}")

            is_bounded = self.left_bound is not None and self.right_bound is not None
            if is_bounded:
                if self.add_bounds in candidates:
                    candidates.remove(self.add_bounds)
                if self.left_bound > 0 and self.remove_O_H in candidates:
                    candidates.remove(self.remove_O_H)
                if self.left_bound > 0 and self.switch_O_H in candidates:
                    candidates.remove(self.switch_O_H)
            else:
                if self.remove_bounds in candidates:
                    candidates.remove(self.remove_bounds)

            return candidates

    
        # Make the formula randomly more restrictive
        def restrict(self, other_formula=None):
            assert self.value in ['once', 'historically', 'yesterday', 'since', 'and', 'or', '->', '>=', 'not']
            candidate_restrictions = self.get_applicable_rewrites('restriction')
            if len(candidate_restrictions) == 0:
                return self
            restriction = np.random.choice(candidate_restrictions)
            old_self = copy.deepcopy(self)
            self = restriction(other_formula)
            if self.get_height() <= EXTRACT_STL.max_height:
                return self
            else:
                return EXTRACT_STL.create_new_individual(EXTRACT_STL.signal_columns, old_self, old_self.max_trace_length, old_self.scaler)
                
            
    
        # Make the formula randomly more general
        def generalize(self, other_formula=None):
            assert self.value in ['once', 'historically', 'yesterday', 'since', 'and', 'or', '->', '>=', 'not']
            candidate_generalizations = self.get_applicable_rewrites('generalization')
            if len(candidate_generalizations) == 0:
                return self
            generalization = np.random.choice(candidate_generalizations)
            old_self = copy.deepcopy(self)
            self = generalization(other_formula)              
            if self.get_height() <= EXTRACT_STL.max_height:
                return self
            else:
                return EXTRACT_STL.create_new_individual(EXTRACT_STL.signal_columns, old_self, old_self.max_trace_length, old_self.scaler)


    
    ################################################### End of the definition of the subclassses: STLTransformer and Formula ###################################################

    
    
    
    # Initialization method of the class EXTRACT_STL
    def __init__(self, data, signal_columns, processes, seed_in=42, min_max_height='1,17', extraction_lambda_lcb=1, extraction_patience=0, maxfar=0., extraction_margin_frac_elements=0, 
                 extraction_max_iter=500, extraction_num_individuals=100, extraction_mutpb=0.5, extraction_crosspb=0.5, minacc=0.5, extraction_boostrap_samples=None, 
                 worst_fitness_aggregation_weight=0.9, extraction_operators='aoinHOSYI', extraction_max_good_witnesses=-1):

        seed_all_stuff(seed_in)
        
        EXTRACT_STL.extraction_patience = extraction_patience
        EXTRACT_STL.min_max_height = min_max_height
        EXTRACT_STL.max_height = int(min_max_height.split(',')[1])
        EXTRACT_STL.signal_columns = signal_columns
        EXTRACT_STL.processes = processes
        EXTRACT_STL.extraction_lambda_lcb = extraction_lambda_lcb
        EXTRACT_STL.column_types = {}
        EXTRACT_STL.extraction_margin_frac_elements = extraction_margin_frac_elements
        EXTRACT_STL.maxfar = maxfar
        EXTRACT_STL.extraction_max_iter = extraction_max_iter
        EXTRACT_STL.extraction_num_individuals = extraction_num_individuals
        EXTRACT_STL.extraction_mutpb = extraction_mutpb
        EXTRACT_STL.extraction_crosspb = extraction_crosspb
        EXTRACT_STL.minacc = minacc
        EXTRACT_STL.extraction_boostrap_samples = extraction_boostrap_samples
        EXTRACT_STL.worst_fitness_aggregation_weight = worst_fitness_aggregation_weight
        EXTRACT_STL.extraction_operators = extraction_operators
        EXTRACT_STL.extraction_max_good_witnesses = extraction_max_good_witnesses

        for c in EXTRACT_STL.signal_columns:
            col_type = re.sub(r'[0-9]+', '', data[c].dtype.name)
            if not col_type in  EXTRACT_STL.accepted_types:
                raise TypeError("Column '"+c+"' type not supported yet:" + col_type)
            EXTRACT_STL.column_types[c] = col_type




    
    
    ###################### HERE IT BEGINS A SEQUENCE OF FUNCTIONS USED TO CALCULATE THE FITNESS OF THE INDIVIDUALS IN DURING THE FORMUAL EXTRACTION PROCESS ######################
    # The overall idea is that each objective returned by these functions, for uniformity, should be a number between -1 and 1, where -1 is worst and 1 is best


    # This function creates a formula based on the individuals passed as input; it just considers those for which the fitness has not already been computed, based on the map passed as input
    @staticmethod
    def get_batman_formula(individuals, map_to_consider, include_fail_unit):
        recycled_or_not = []
        formula = "BATMAN("
        for ind in individuals:
            cache_key = str(ind)
            if include_fail_unit:
                cache_key += "_" + ind.fail_unit
            if cache_key in map_to_consider:
                EXTRACT_STL.num_recycled += 1
                recycled_or_not.append(True)
            else:
                recycled_or_not.append(False)
                formula += str(ind) + ","
        formula = formula[:-1] + ")"
        return formula, recycled_or_not  


    # Input: robs, which is a numpy array of shape (N_formulas x N_traces, with possibly N_formulas = 1) obtained by aggregating over the temporal dimension of the trace (in the case of good traces), or
    #         a numpy array of shape (N_traces,) in the case of failure traces
    # Input: kind_of_traces, whether the robs in input come from failure or good training or good early stopping
    # Output: for each formula, it provides the bootstrap lower confidence bound estimate for the robustnesses
    # Online reference: https://dl.acm.org/doi/pdf/10.1145/2464576.2482690
    @staticmethod
    def get_bootstrap_lcb(robs, kind_of_traces):
        replace = (EXTRACT_STL.extraction_boostrap_samples != 1)
        n_boot = EXTRACT_STL.extraction_boostrap_samples
        frac = EXTRACT_STL.extraction_margin_frac_elements
        lam = EXTRACT_STL.extraction_lambda_lcb
        # Keep bootstrap draws fixed across the whole extraction run.
        assert EXTRACT_STL.extraction_bootstrap_seed is not None
        rng = np.random.default_rng(EXTRACT_STL.extraction_bootstrap_seed) 

        bootstrap_values = []

        if kind_of_traces == 'failure':
            assert len(robs.shape) == 1
            if len(robs) > 1:
                robs_head = robs[:1]
                robs_tail = robs[1:]
                n_tail = len(robs_tail)
                for _ in range(n_boot):
                    sampled_tail = rng.choice(robs_tail, size=n_tail, replace=replace)
                    sample_robs = np.append(robs_head, sampled_tail)
                    bootstrap_values.append(tail_mean(sample_robs, frac=frac, tail='lower'))
            else:
                bootstrap_values.append(robs[0])
            bootstrap_values = np.asarray(bootstrap_values, dtype=numpy_float_precision)
            assert len(bootstrap_values.shape) == 1
            return np.clip(np.mean(bootstrap_values) - lam * np.std(bootstrap_values), -1, 1)
        else:
            assert len(robs.shape) == 2
            if kind_of_traces == 'good_training':
                unique_serials = EXTRACT_STL.unique_training_good_witnesses_all_serial_numbers
                blocks = EXTRACT_STL.bootstrap_blocks_training
            elif kind_of_traces == 'good_early_stopping':
                unique_serials = EXTRACT_STL.unique_early_stopping_good_witnesses_all_serial_numbers
                blocks = EXTRACT_STL.bootstrap_blocks_early_stopping
            else:
                assert False, "Wrongly specified kind of traces."
            n_unique = len(unique_serials)
            assert len(blocks) == n_unique
            for _ in range(n_boot):
                if replace:
                    sample_pos = rng.integers(0, n_unique, size=n_unique)
                else:
                    sample_pos = rng.permutation(n_unique)
                sample_indices = np.concatenate(blocks[sample_pos])

                sample_robs = robs[:, sample_indices]
                bootstrap_values.append(tail_mean(sample_robs, frac=frac, tail='upper'))

            bootstrap_values = np.asarray(bootstrap_values, dtype=numpy_float_precision)
            assert len(bootstrap_values.shape) == 2
            assert bootstrap_values.shape[0] == n_boot
            return np.clip(np.mean(bootstrap_values, axis=0) + lam * np.std(bootstrap_values, axis=0), -1, 1)
        
    
    '''
    # Input: robs, which is a numpy array of shape (N_formulas x N_traces, with possibly N_formulas = 1) obtained by aggregating over the temporal dimension of the trace (in the case of good traces), or
    #         a numpy array of shape (N_traces,) in the case of failure traces 
    # Input: kind_of_traces, whether the robs in input come from failure or good training or good early stopping
    # Output: for each formula, it provides the boostrap lower confidence bound estimate for the robustnesses
    # Online reference: https://dl.acm.org/doi/pdf/10.1145/2464576.2482690
    @staticmethod
    def get_bootstrap_lcb(robs, kind_of_traces):
        if EXTRACT_STL.extraction_boostrap_samples == 1:
            replace = False
        else:
            replace = True
        bootstrap_values = []   
        if kind_of_traces == 'failure':
            assert len(robs.shape) == 1
            if len(robs) > 1:
                for i in range(EXTRACT_STL.extraction_boostrap_samples):  
                    sample_robs = np.append(robs[:1], np.random.choice(robs[1:], size=len(robs[1:]), replace=replace))
                    bootstrap_values.append(tail_mean(sample_robs, frac=EXTRACT_STL.extraction_margin_frac_elements, tail='lower'))
            else:
                bootstrap_values.append(robs[0])
            bootstrap_values = np.asarray(bootstrap_values)
            assert len(bootstrap_values.shape) == 1
            return np.clip(np.mean(bootstrap_values) - EXTRACT_STL.extraction_lambda_lcb*np.std(bootstrap_values), -1, 1)
        else:   
            assert len(robs.shape) == 2
            if kind_of_traces == 'good_training':
                unique_serials = EXTRACT_STL.unique_training_good_witnesses_all_serial_numbers
                all_serials = EXTRACT_STL.training_good_witnesses_all_serial_numbers
                serial_to_indices = EXTRACT_STL.serial_to_indices_training
            elif kind_of_traces == 'good_early_stopping':
                unique_serials = EXTRACT_STL.unique_early_stopping_good_witnesses_all_serial_numbers
                all_serials = EXTRACT_STL.early_stopping_good_witnesses_all_serial_numbers
                serial_to_indices = EXTRACT_STL.serial_to_indices_early_stopping
            else:
                assert False, "Wrongly specified kind of traces."  
            for i in range(EXTRACT_STL.extraction_boostrap_samples):  
                sample_serials = np.random.choice(unique_serials, size=len(unique_serials), replace=replace)
                sample_indices = np.concatenate([serial_to_indices[serial] for serial in sample_serials])
                sample_robs = robs[:, sample_indices]
                bootstrap_values.append(tail_mean(sample_robs, frac=EXTRACT_STL.extraction_margin_frac_elements, tail='upper'))
            bootstrap_values = np.asarray(bootstrap_values)
            assert len(bootstrap_values.shape) == 2
            assert bootstrap_values.shape[0] == EXTRACT_STL.extraction_boostrap_samples
            return np.clip(np.mean(bootstrap_values, axis=0) + EXTRACT_STL.extraction_lambda_lcb*np.std(bootstrap_values, axis=0), -1, 1)
    '''

    # This procedure calculates the robustness of a (set of) formulas on the good witnesses passed as input
    # Called by: evalIndividual (with merged=True) and evalIndividualForConstantOptimization (with merged=False)
    # "merged" is a flag which says whether the good_wit in input are the merging of training and early stopping good witnesses, or just one of the two (note that the return values change)
    # "which_good_wit": when just one set of good witnesses is passed, it discerns which one of the two is between training and early stopping ones
    @staticmethod
    def aux_evalIndividual(good_wit, batman_formula, paddings, merged=False, which_good_wit=None):
        assert not((not merged) and (which_good_wit is None))
        # good witness traces, formula must evaluate to false on them
        with torch.no_grad():
            assert 'BATMAN' in batman_formula
            parsed_formula_function = EXTRACT_STL.parser.parse(batman_formula) # `formula` is a string
            robs = parsed_formula_function(good_wit) # n_formulas x n_traces x length_traces
            mask = torch.isposinf(robs)
            robs[mask] = 1.0
            mask = torch.isneginf(robs)
            robs[mask] = -1.0
            # Create mask_max
            time_indices = torch.arange(robs.shape[2], device=robs.device, dtype=torch_int_precision)
            mask_max = time_indices.unsqueeze(0) >= paddings.unsqueeze(1)
            # Expand mask_max to match robs shape
            mask_max_expanded = mask_max.unsqueeze(0).expand(robs.shape[0], -1, -1)
            # Apply the mask to robs
            robs_masked = robs.masked_fill_(mask_max_expanded, -torch.inf)
            # Replace NaNs with negative infinity
            mask = torch.isnan(robs_masked)
            robs_masked[mask] = -torch.inf
            # Compute max_over_time
            max_over_time = robs_masked.max(dim=2).values  # Shape: (N_formulas, N_traces) : for each trace it keeps just the maximum observed robustness
            max_over_time = max_over_time.cpu().numpy().astype(numpy_float_precision)
            if merged:
                neg_robs_good = EXTRACT_STL.get_bootstrap_lcb(max_over_time[:, :EXTRACT_STL.good_witnesses_training.shape[0]], kind_of_traces="good_training")
                neg_robs_good_early_stopping = EXTRACT_STL.get_bootstrap_lcb(max_over_time[:, EXTRACT_STL.good_witnesses_training.shape[0]:], kind_of_traces="good_early_stopping")           
                FPs = (max_over_time >= 0).sum(axis=1)  # Shape: (N_formulas,)
                TNs = max_over_time.shape[1] - FPs
                return TNs, FPs, -neg_robs_good, -neg_robs_good_early_stopping  # reversed robustnesses, so I maximize them (the original ones on good traces they should be < 0); it returns 3 lists with length equal to the number of individuals (formulas)    
            else:
                # Compute neg_robs
                neg_robs = EXTRACT_STL.get_bootstrap_lcb(max_over_time, kind_of_traces=which_good_wit)
                # Compute FP and TN
                FP = (max_over_time >= 0).sum(axis=1)  # Shape: (N_formulas,)
                TN = max_over_time.shape[1] - FP
                return TN, FP, -neg_robs  # reversed robustnesses, so I maximize them (the original ones on good traces they should be < 0); it returns 3 lists with length equal to the number of individuals (formulas)                  



    # Now we define the evaluation function for each individual  
    # This is the main procedure called by: run_extract_stl
    # As such, it receives in input a multitude of individuals, each linked to a specific failure unit in the batch
    @staticmethod
    def evalIndividual(individuals):
        # Let us begin with the failure traces
        all_fitness_acc, all_trace_margin_rob, all_trace_margin_rob_early_stopping, all_non_working_on_original_trace = [], [], [], []
        unit_individuals_indexes = []        
        for unit in EXTRACT_STL.fail_traces_training.keys():
            unit_individuals = [(i_ind, ind) for i_ind, ind in enumerate(individuals) if ind.fail_unit == unit]
            if len(unit_individuals) == 0:
                continue # cannot put an assert here, because when evaluating the offspring there can be units without formulas
            unit_individuals_indexes.extend([i[0] for i in unit_individuals])
            unit_individuals = [i[1] for i in unit_individuals]
            formula, recycled_or_not = EXTRACT_STL.get_batman_formula(
                unit_individuals,
                EXTRACT_STL.formula_unit_map_failure_training_robustness,
                include_fail_unit=True,
            )
            if formula != 'BATMAN)':
                with torch.no_grad():
                    #with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
                    assert 'BATMAN' in formula
                    parsed_formula_function = EXTRACT_STL.parser.parse(formula)
                    all_robs = parsed_formula_function(EXTRACT_STL.fail_traces_all_concat[unit]).cpu().numpy().astype(numpy_float_precision)   # n_formulas x n_traces x length_traces 
                    assert all_robs.shape[0] + np.sum(recycled_or_not) == len(unit_individuals)
                    #print(prof.key_averages().table(sort_by="cuda_time_total"))
                all_robs = np.nan_to_num(all_robs, nan=np.nan, posinf = 1, neginf = -1) # like in the monitoring pool
            else: 
                assert np.sum(recycled_or_not) == len(unit_individuals) # all recycled
            n_reads = 0
            for i in range(len(unit_individuals)):
                if recycled_or_not[i]:
                    all_fitness_acc.append(EXTRACT_STL.formula_unit_map_failure_overall_accuracy[str(unit_individuals[i]) + "_" + unit])
                    all_trace_margin_rob.append(EXTRACT_STL.formula_unit_map_failure_training_robustness[str(unit_individuals[i]) + "_" + unit])
                    all_trace_margin_rob_early_stopping.append(EXTRACT_STL.formula_unit_map_failure_early_stopping_robustness[str(unit_individuals[i]) + "_" + unit])
                    all_non_working_on_original_trace.append(EXTRACT_STL.formula_unit_map_non_working_on_original_trace[str(unit_individuals[i]) + "_" + unit])
                else:
                    robs = all_robs[n_reads,:,:]        # n_traces x length_traces  (fixed formula)
                    n_reads += 1

                    running_robs = np.full((robs.shape[0], 2, robs.shape[1]+1), -1., dtype=numpy_float_precision)
                    running_robs[:, 0, 1:] = np.maximum.accumulate(robs, axis=1) # for the negative part
                    running_robs[:, 0, 0] = robs[:, 0] + 0.001 # limit case in which there is no negative part
                    running_robs[:, 1, :-1] = robs # for the positive part
                    running_robs[:, 1, -1] = np.max(robs[:, 1:], axis=1) # limit case in which there is no positive part
                    # Negating to allow for the min calculation, then re-negating
                    running_robs[:, 0, :] = -running_robs[:, 0, :]
                    robs_pairwise = np.min(running_robs, axis=1)
                    running_robs[:, 0, :] = -running_robs[:, 0, :]
                    selected_idx = np.argmax(robs_pairwise, axis=-1)
                    traces_margins = np.take_along_axis(robs_pairwise, selected_idx[:, np.newaxis], -1)  # num_traces x 1 : it tells me, for each trace, the robustness provided by the best splitting point
                    
                    trace_margin_rob = EXTRACT_STL.get_bootstrap_lcb(traces_margins[:len(EXTRACT_STL.fail_traces_training[unit]),0], kind_of_traces="failure")   # for the first part, i.e., the training failure traces
                    fitness_acc = np.sum((np.take_along_axis(running_robs[:, 1], selected_idx[:, np.newaxis], -1)[1:,:] >= 0) & (np.take_along_axis(running_robs[:, 0], selected_idx[:, np.newaxis], -1)[1:,:] < 0)) / (len(running_robs)-1) # disregarding the first of the two occurrences of the original failure trace
                    non_working_on_original_trace = (running_robs[0, 1, selected_idx[0]] < 0) | (running_robs[0, 0, selected_idx[0]] >= 0) # at index 0 there is one of the two occurrences of the original failure trace
                    assert not(fitness_acc == 1 and non_working_on_original_trace)

                    # Now normalize the obtained values            
                    assert fitness_acc >= 0 and fitness_acc <= 1, fitness_acc
                    assert trace_margin_rob >= -1.001 and trace_margin_rob <= 1.001, str(trace_margin_rob) 
                    trace_margin_rob = max(-1., min(1., trace_margin_rob))

                    trace_margin_rob_early_stopping = EXTRACT_STL.get_bootstrap_lcb(traces_margins[len(EXTRACT_STL.fail_traces_training[unit]):,0], kind_of_traces="failure")   # for the second part, i.e., early stopping failure traces
                    assert trace_margin_rob_early_stopping >= -1.001 and trace_margin_rob_early_stopping <= 1.001, str(trace_margin_rob_early_stopping) 
                    
                    all_fitness_acc.append(fitness_acc)
                    all_trace_margin_rob.append(trace_margin_rob)
                    all_trace_margin_rob_early_stopping.append(trace_margin_rob_early_stopping)
                    all_non_working_on_original_trace.append(non_working_on_original_trace)


        # Before proceeding, we need to sort the lists used for the failure traces according to the indexes selected for each unit
        sorted_lists = sorted(
            zip(unit_individuals_indexes, all_fitness_acc, all_trace_margin_rob, all_trace_margin_rob_early_stopping, all_non_working_on_original_trace),
            key=lambda x: x[0]
        )
        _, sorted_all_fitness_acc, sorted_all_trace_margin_rob, all_trace_margin_rob_early_stopping, sorted_all_non_working_on_original_trace = zip(*sorted_lists)
        all_fitness_acc = list(sorted_all_fitness_acc)
        all_trace_margin_rob = list(sorted_all_trace_margin_rob)
        all_trace_margin_rob_early_stopping = list(all_trace_margin_rob_early_stopping)
        all_non_working_on_original_trace = list(sorted_all_non_working_on_original_trace)
        

        # Now we have the training good traces and those used for early stopping score calculation: we combine them all together, then partition again the obtained robustnesses
        # For the fitness used during the evolutionary process
        formula, recycled_or_not = EXTRACT_STL.get_batman_formula(
            individuals,
            EXTRACT_STL.formula_unit_map_training_good_witnesses_score,
            include_fail_unit=False,
        )
        if formula != 'BATMAN)':
            all_TNs, all_FPs, neg_robs_good, neg_robs_good_early_stopping = EXTRACT_STL.aux_evalIndividual(good_wit=torch.cat((EXTRACT_STL.good_witnesses_training,EXTRACT_STL.good_witnesses_early_stopping), dim=0), 
                                                                                                            batman_formula=formula, paddings=torch.cat((EXTRACT_STL.start_paddings_good,EXTRACT_STL.start_paddings_early_stop), dim=0),
                                                                                                            merged=True)
            assert len(neg_robs_good) + np.sum(recycled_or_not) == len(individuals)
        else:
            assert np.sum(recycled_or_not) == len(individuals)
        
        return_score_good = []
        return_score_early_stopping = []
        return_overall_fars = []
        n_reads = 0
        for i in range(len(individuals)):
            if recycled_or_not[i]:
                return_overall_fars.append(EXTRACT_STL.formula_unit_map_overall_far[str(individuals[i])])
                return_score_good.append(EXTRACT_STL.formula_unit_map_training_good_witnesses_score[str(individuals[i])])
                return_score_early_stopping.append(EXTRACT_STL.formula_unit_map_early_stopping_good_witnesses_score[str(individuals[i])])
            else:
                if neg_robs_good[n_reads] > 1.001 or neg_robs_good[n_reads] < -1.001:
                    assert False, neg_robs_good[n_reads]
                tmp_score = max(-1.,min(1., neg_robs_good[n_reads]))
                return_score_good.append(tmp_score)
                if neg_robs_good_early_stopping[n_reads] > 1.001 or neg_robs_good_early_stopping[n_reads] < -1.001:
                    assert False, neg_robs_good_early_stopping[n_reads]
                tmp_score = max(-1.,min(1., neg_robs_good_early_stopping[n_reads]))
                return_score_early_stopping.append(tmp_score)
                denom = all_FPs[n_reads] + all_TNs[n_reads]
                if denom > 0:
                    FAR = all_FPs[n_reads] / denom
                else:
                    FAR = 0 
                assert FAR >= 0 and FAR <= 1
                return_overall_fars.append(FAR)
                n_reads += 1
            
        
        # Finally, we assemble the result
        assert len(all_fitness_acc) == len(individuals) and len(all_trace_margin_rob) == len(individuals) and len(all_trace_margin_rob_early_stopping) == len(individuals) and len(all_non_working_on_original_trace) == len(individuals)
        
        all_fitness = []
        for i in range(len(all_fitness_acc)):
            all_fitness.append({'overall_acc':all_fitness_acc[i], 'fitness_failure_training':all_trace_margin_rob[i], 'fitness_failure_early_stopping':all_trace_margin_rob_early_stopping[i],
                                'fitness_good_training':return_score_good[i], 'fitness_good_early_stopping':return_score_early_stopping[i], 
                                'non_working_on_original_trace':all_non_working_on_original_trace[i], 'overall_far':return_overall_fars[i]})

        return all_fitness

    

    # This method evaluates a single given formula on the training bad traces and good traces, returning the two robustnesses
    @staticmethod
    def evalIndividualForConstantOptimization(formula_string, formula_unit):   
        formula = "BATMAN(" + formula_string + ")"
        assert not ',' in formula # it must be a single formula

        # Let us begin with the failure traces
        with torch.no_grad():
            assert 'BATMAN' in formula
            parsed_formula_function = EXTRACT_STL.parser.parse(formula)
        robs = parsed_formula_function(EXTRACT_STL.fail_traces_training[formula_unit]).cpu().numpy().astype(numpy_float_precision)    # num_traces x length_traces
        robs = np.nan_to_num(robs, nan=np.nan, posinf = 1, neginf = -1)
        if len(robs.shape) == 3 and robs.shape[0] == 1:
            robs = robs[0,:,:]

        running_robs = np.full((robs.shape[0], 2, robs.shape[1]+1), -1., dtype=numpy_float_precision)
        running_robs[:, 0, 1:] = np.maximum.accumulate(robs, axis=1) # for the negative part
        running_robs[:, 0, 0] = robs[:, 0] + 0.001 # limit case in which there is no negative part
        running_robs[:, 1, :-1] = robs # for the positive part
        running_robs[:, 1, -1] = np.max(robs[:, 1:], axis=1) # limit case in which tehre is no positive part
        # Negating to allow for the min calculation, then re-negating
        running_robs[:, 0, :] = -running_robs[:, 0, :]
        robs_pairwise = np.min(running_robs, axis=1)
        running_robs[:, 0, :] = -running_robs[:, 0, :]
        selected_idx = np.argmax(robs_pairwise, axis=-1)
        traces_margins = np.take_along_axis(robs_pairwise, selected_idx[:, np.newaxis], -1)      # num_traces x 1 : for each trace, it tells me the robustness of the best splitting point

        trace_margin_rob = EXTRACT_STL.get_bootstrap_lcb(traces_margins[:,0], kind_of_traces="failure")
        
        # Now normalize the obtained values            
        assert trace_margin_rob >= -1.001 and trace_margin_rob <= 1.001, str(trace_margin_rob) 
        trace_margin_rob = max(-1., min(1., trace_margin_rob))

        # Now consider all the good witnesses
        _, _, neg_robs = EXTRACT_STL.aux_evalIndividual(good_wit=EXTRACT_STL.good_witnesses_training, batman_formula=formula, paddings=EXTRACT_STL.start_paddings_good, merged=False, which_good_wit="good_training")
        assert len(neg_robs) == 1
        neg_robs = neg_robs[0]
        assert neg_robs <= 1.00001 and neg_robs >= -1.00001

        return {'fitness_failure_training':trace_margin_rob, 'fitness_good_training':neg_robs}
        

    ###################### HERE IT FINISHES THE SEQUENCE OF FUNCTIONS USED TO CALCULATE THE FITNESS OF THE INDIVIDUALS IN THE EVOLUTIONARY ALGORITHM ######################


    
    # Function to aggregate the two fitness values of an individual (i.e., the margin on the good traces and the margin on the bad traces)
    def fitness_aggregator(a, b, mode=None):
        a_norm = (a + 1) / 2    # value between 0 and 1, instead of -1 and 1
        b_norm = (b + 1) / 2    # value between 0 and 1, instead of -1 and 1

        if mode == 'harmonic':
            # Harmonic mean
            if a_norm == 0 and b_norm == 0:
                return 0
            else:
                return 2*a_norm*b_norm / (a_norm+b_norm)
        elif mode == 'arithmetic':
            return (a_norm + b_norm) / 2
        elif mode == 'geometric':
            return np.sqrt(a_norm * b_norm)
        elif mode == 'fail':
            # Only fail traces
            return a_norm
        elif mode == 'min':
            return min(a_norm, b_norm)
        elif mode == 'min_weighted':
            worst_norm = min(a_norm, b_norm)
            best_norm = max(a_norm, b_norm)
            weight_worst_norm = EXTRACT_STL.worst_fitness_aggregation_weight
            return worst_norm*weight_worst_norm + best_norm*(1-weight_worst_norm)
        elif mode == 'smooth_min':
            alpha = 20
            return min(max(0,-(1/alpha)*np.log(np.e**(-alpha*a_norm) + np.e**(-alpha*b_norm))),1)
        else:
            assert False, "unsupported fitness aggregation"


    
    def optimize_constants(ind, iters=opti_iterations):     
        # It is assumed that the ind has at least something to be optimized
        float_values_ref, bounds_ref = ind.get_numerical_parameters_references() 
        def fitness_function(opt_values, prev_formula, float_values_ref, bounds_ref):
            for fvr_i, fvr in enumerate(float_values_ref):
                fvr.right_subformula = str(max(0, min(1, opt_values[fvr_i])))
            for br_i, br in enumerate(bounds_ref):
                lb = opt_values[len(float_values_ref) + br_i]
                rb = opt_values[len(float_values_ref) + len(bounds_ref) + br_i]
                lb, rb = (lb, rb) if lb <= rb else (rb, lb)
                lb = int(min(prev_formula.max_trace_length-1, max(0, lb*prev_formula.max_trace_length)))
                rb = int(min(prev_formula.max_trace_length-1, max(0, rb*prev_formula.max_trace_length)))
                br.left_bound = lb
                br.right_bound = rb
            new_fit = EXTRACT_STL.evalIndividualForConstantOptimization(str(prev_formula), prev_formula.fail_unit)
            fitness = (np.nan_to_num(new_fit['fitness_failure_training'], 0), np.nan_to_num(new_fit['fitness_good_training'], 0))
            score = EXTRACT_STL.fitness_aggregator(fitness[0],fitness[1], mode=EXTRACT_STL.fitness_aggregation_mode)
            return 1-score

        float_vals = [] 
        for fvr in float_values_ref:
            float_vals.append(float(fvr.right_subformula))
        for br in bounds_ref:
            float_vals.append(float(br.left_bound)/ind.max_trace_length)
        for br in bounds_ref:
            float_vals.append(float(br.right_bound)/ind.max_trace_length)
        
        bounds = [(0.0, 1.0) for _ in float_vals]  

        result = minimize(fitness_function, 
                          float_vals, 
                          args=(ind, float_values_ref, bounds_ref), 
                          bounds=bounds, method='COBYLA', options={'maxiter': iters})  

        opt_values = result.x
        
        for fvr_i, fvr in enumerate(float_values_ref):
            fvr.right_subformula = str(max(0, min(1, opt_values[fvr_i]))) 
        for br_i, br in enumerate(bounds_ref):
            lb = opt_values[len(float_values_ref) + br_i]
            rb = opt_values[len(float_values_ref) + len(bounds_ref) + br_i]
            lb, rb = (lb, rb) if lb <= rb else (rb, lb)
            lb = int(min(ind.max_trace_length-1, max(0, lb*ind.max_trace_length)))
            rb = int(min(ind.max_trace_length-1, max(0, rb*ind.max_trace_length)))
            br.left_bound = lb
            br.right_bound = rb
        
        return ind


    
    # prev_formula_copied must be a deepcopy of a formula, because it gets modified in-place here
    # this procedure creates a new individual from scratch or mutating a previous one passed as input
    def create_new_individual(signal_columns, prev_formula_copied, t_len, scl, new_base=False, feature_sampling_distribution=None):
        if feature_sampling_distribution is not None:
            feature_sampling_distribution = np.asarray(feature_sampling_distribution, dtype=numpy_float_precision)
            assert len(feature_sampling_distribution) == len(signal_columns), "feature_sampling_distribution length must match signal_columns length"
            assert np.all(np.isfinite(feature_sampling_distribution)) and np.all(feature_sampling_distribution >= 0), "feature_sampling_distribution must contain finite non-negative values"

        def sample_sensor_feature(avoid_feature=None):
            candidates = list(signal_columns)
            if avoid_feature is not None and avoid_feature in candidates and len(candidates) > 1:
                candidates = [c for c in candidates if c != avoid_feature]

            if feature_sampling_distribution is None:
                return np.random.choice(candidates)

            if len(candidates) == len(signal_columns):
                weights = feature_sampling_distribution
            else:
                candidate_idxs = [signal_columns.index(c) for c in candidates]
                weights = feature_sampling_distribution[candidate_idxs]

            total_weight = np.sum(weights, dtype=numpy_float_precision)
            if total_weight <= 0:
                return np.random.choice(candidates)

            probs = weights / total_weight
            return np.random.choice(candidates, p=probs)

        def collect_formula_nodes(root_formula, value=None):
            nodes = []

            def traverse(current_formula):
                if value is None or current_formula.value == value:
                    nodes.append(current_formula)
                if isinstance(current_formula.left_subformula, EXTRACT_STL.Formula):
                    traverse(current_formula.left_subformula)
                if isinstance(current_formula.right_subformula, EXTRACT_STL.Formula):
                    traverse(current_formula.right_subformula)

            traverse(root_formula)
            return nodes

        def replace_child(parent_formula, old_child, new_child):
            if parent_formula.left_subformula is old_child:
                parent_formula.left_subformula = new_child
            elif parent_formula.right_subformula is old_child:
                parent_formula.right_subformula = new_child
            else:
                raise ValueError("The formula tree contains an inconsistent parent pointer")

        def insert_yesterday(root_formula):
            insertion_candidates = collect_formula_nodes(root_formula)
            for target_formula in random.sample(insertion_candidates, len(insertion_candidates)):
                # try multiple candidates for insertion, until one works (= respects the formula height constraint)
                old_parent = target_formula.parent_formula
                wrapper = EXTRACT_STL.Formula(
                    target_formula.max_trace_length,
                    target_formula.scaler,
                    'yesterday',
                    None,
                    None,
                    target_formula,
                    None,
                    old_parent,
                )
                wrapper.fail_unit = target_formula.fail_unit
                if old_parent is None:
                    mutated_root = wrapper
                else:
                    replace_child(old_parent, target_formula, wrapper)
                    mutated_root = root_formula
                target_formula.parent_formula = wrapper

                if mutated_root.get_height() <= EXTRACT_STL.max_height:
                    return mutated_root

                # Undo the insertion and try another subtree.
                target_formula.parent_formula = old_parent
                if old_parent is not None:
                    replace_child(old_parent, wrapper, target_formula)

            return None

        def remove_yesterday(root_formula, yesterday_nodes):
            node_to_remove = random.choice(yesterday_nodes)
            replacement = node_to_remove.left_subformula
            old_parent = node_to_remove.parent_formula
            replacement.parent_formula = old_parent
            if old_parent is None:
                return replacement
            replace_child(old_parent, node_to_remove, replacement)
            return root_formula

        if 'Y' in EXTRACT_STL.extraction_operators:
            base_threshold = 0.20
            yesterday_threshold = 0.40
            sensor_threshold = 0.60
            parameter_threshold = 0.80
        else:
            base_threshold = 0.25
            yesterday_threshold = None
            sensor_threshold = 0.50
            parameter_threshold = 0.75

        flip_coin = np.random.rand()
        if flip_coin < base_threshold or new_base:
            # create a new base element
            first_el = sample_sensor_feature()
            if np.random.rand() > 0.5 or len(EXTRACT_STL.signal_columns) == 1:
                second_el = np.random.rand()
            else:
                second_el = sample_sensor_feature(avoid_feature=first_el)
            formula = EXTRACT_STL.Formula(t_len, scl, '>=', None, None, str(first_el), str(second_el), None)
            if len(EXTRACT_STL.units_for_pop_init) > 0:
                formula.fail_unit = EXTRACT_STL.units_for_pop_init.pop(0)
            else:
                formula.fail_unit = random.sample(list(EXTRACT_STL.fail_traces_training.keys()),1)[0]
            formula.max_trace_length = t_len
            formula.scaler = scl
            return formula
        elif yesterday_threshold is not None and flip_coin < yesterday_threshold:
            yesterday_nodes = collect_formula_nodes(prev_formula_copied, 'yesterday')
            if yesterday_nodes and np.random.rand() < 0.5:
                return remove_yesterday(prev_formula_copied, yesterday_nodes)

            mutated_formula = insert_yesterday(prev_formula_copied)
            if mutated_formula is not None:
                return mutated_formula
            if yesterday_nodes:
                # Another possibility to remove yesterday, if you could not add it
                return remove_yesterday(prev_formula_copied, yesterday_nodes)
            # if everything fails, you return the formula as it was
            return prev_formula_copied
        elif flip_coin < sensor_threshold and len(EXTRACT_STL.signal_columns) > 2:
            # change one of the sensors on the left side of a ">=", or change one constant to a sensor on the right of a ">="
            get_sensor_change_candidates = prev_formula_copied.get_sensor_change_candidates()
            to_be_updated = np.random.choice(get_sensor_change_candidates)
            new_el = sample_sensor_feature()
            while new_el == to_be_updated.left_subformula or new_el == to_be_updated.right_subformula:
                new_el = sample_sensor_feature()
            if np.random.rand() < 0.5:
                to_be_updated.left_subformula = new_el
            else:
                to_be_updated.right_subformula = new_el
            return prev_formula_copied
        elif flip_coin < parameter_threshold:
            # randomly change all constants in the individual
            float_values_ref, bounds_ref = prev_formula_copied.get_numerical_parameters_references() 
            for fvr in float_values_ref:
                fvr.right_subformula = str(np.random.rand())
            for br in bounds_ref:
                lb = np.random.rand()
                rb = np.random.rand()
                lb, rb = (lb, rb) if lb <= rb else (rb, lb)
                lb = int(min(int(lb * prev_formula_copied.max_trace_length), prev_formula_copied.max_trace_length-1))
                rb = int(min(int(rb * prev_formula_copied.max_trace_length), prev_formula_copied.max_trace_length-1))
                br.left_bound = lb
                br.right_bound = rb
            # if there are no numerical values in the formula, it is returned as it was
            return prev_formula_copied
        else:
            # change fail unit
            prev_formula_copied.update_fail_unit(random.sample(list(EXTRACT_STL.fail_traces_training.keys()),1)[0])
            return prev_formula_copied


    
    # It takes in input the deepcopy of a formula and a pool of other formulas to consider for crossover
    def perform_crossover(prev_formula_copied, other_formulas):
        crossover_point = prev_formula_copied.get_random_nonleaf_subformula(no_ok_operators=[])
        prev_formula_copied_fallback = copy.deepcopy(prev_formula_copied) # needed if I exceed the allowed tree height
        incompatible_nodes = []
        if crossover_point.parent_formula is not None:
            incompatible_nodes = crossover_point.nodes_incompatibility[crossover_point.parent_formula.value]
        other_subformula = None
        for other_formula in random.sample(other_formulas, len(other_formulas)):
            if str(prev_formula_copied) != str(other_formula):
                other_subformula = other_formula.get_random_nonleaf_subformula(no_ok_operators=incompatible_nodes)
                if other_subformula is not None and str(prev_formula_copied) != str(other_subformula):
                    break
        if other_subformula is not None:
            copied_subformula = copy.deepcopy(other_subformula)
            copied_subformula.update_fail_unit(prev_formula_copied.fail_unit)
            copied_subformula.parent_formula = crossover_point.parent_formula
            if crossover_point.parent_formula is not None:
                # if the crossover point is not the root...
                if crossover_point.parent_formula.right_subformula is None:
                    crossover_point.parent_formula.left_subformula = copied_subformula
                else:
                    if crossover_point.parent_formula.right_subformula is crossover_point:
                        crossover_point.parent_formula.right_subformula = copied_subformula
                    else:
                        crossover_point.parent_formula.left_subformula = copied_subformula
                if prev_formula_copied.get_height() <= EXTRACT_STL.max_height:
                    return prev_formula_copied
                else:
                    return EXTRACT_STL.create_new_individual(EXTRACT_STL.signal_columns, prev_formula_copied_fallback, prev_formula_copied_fallback.max_trace_length, prev_formula_copied_fallback.scaler)
            else:
                # the crossover point is the root
                if copied_subformula.get_height() > EXTRACT_STL.max_height:
                    raise AssertionError("Crossover donor exceeds max... this should never happen!")
                return copied_subformula
        else:
            return EXTRACT_STL.create_new_individual(EXTRACT_STL.signal_columns, prev_formula_copied, prev_formula_copied.max_trace_length, prev_formula_copied.scaler)
                
    

    def select_individuals(inds, unit_map_numinstances, mode=selection_mode):
        return_inds = []
        discarded_inds = []
        if mode == 'best':
            # take the best individuals
            for unit in EXTRACT_STL.fail_traces_training.keys():
                unit_inds = [ind for ind in inds if ind.fail_unit == unit]
                unit_inds.sort(key=lambda x: EXTRACT_STL.fitness_aggregator(x.fitness_elements[0],x.fitness_elements[1], mode=EXTRACT_STL.fitness_aggregation_mode), reverse=True)
                return_inds.extend(unit_inds[:unit_map_numinstances[unit]])
                discarded_inds.extend(unit_inds[unit_map_numinstances[unit]:])
        elif mode == 'elitist_tournament':
            print("WARNING: for elitist_tournament, discarded_inds still has to be implemented")
            tournament_size = 2
            for unit in EXTRACT_STL.fail_traces_training.keys():
                unit_inds = [ind for ind in inds if ind.fail_unit == unit]
                unit_inds.sort(key=lambda x: EXTRACT_STL.fitness_aggregator(x.fitness_elements[0],x.fitness_elements[1], mode=EXTRACT_STL.fitness_aggregation_mode), reverse=True)
                return_inds.append(unit_inds[0])
                for k in range(unit_map_numinstances[unit]-1):
                    candidates = random.sample(unit_inds, tournament_size)
                    candidates.sort(key=lambda x: EXTRACT_STL.fitness_aggregator(x.fitness_elements[0],x.fitness_elements[1], mode=EXTRACT_STL.fitness_aggregation_mode), reverse=True)
                    return_inds.append(candidates[0])
        else:
            assert False, "unexpected selection mode"
        return return_inds, discarded_inds


    
    # Function that implements the formula extraction process
    def run_extract_stl(self, fail_traces, scl, alg_seed=42, good_witnesses_extraction=None, warm_start_formulas=None, feature_sampling_distribution=None):

        EXTRACT_STL.fitness_aggregation_mode = 'min_weighted'
        EXTRACT_STL.num_recycled = 0

        assert isinstance(good_witnesses_extraction, pd.DataFrame)
        assert "good_witness_trace_id" in good_witnesses_extraction.columns
        assert "serial_number" in good_witnesses_extraction.columns

        trace_groups = good_witnesses_extraction.groupby("good_witness_trace_id", sort=False).indices
        trace_indices = list(trace_groups.values())
        n_good_witnesses = len(trace_indices)
        assert n_good_witnesses > 0, "No good witness traces found in extraction input"

        sensor_values = good_witnesses_extraction[EXTRACT_STL.signal_columns].to_numpy(dtype=numpy_float_precision, copy=False)
        serial_values = good_witnesses_extraction["serial_number"].to_numpy()
        good_witness_traces_np = []
        good_witnesses_serial_numbers = np.empty(n_good_witnesses, dtype=serial_values.dtype)
        good_witnesses_lengths = np.empty(n_good_witnesses, dtype=numpy_int_precision)

        for i, row_indices in enumerate(trace_indices):
            trace_np = sensor_values[row_indices]
            good_witness_traces_np.append(trace_np)
            good_witnesses_serial_numbers[i] = serial_values[row_indices[0]]
            good_witnesses_lengths[i] = trace_np.shape[0]

        unique_good_witnesses_serial_numbers = list(np.unique(good_witnesses_serial_numbers))


        print("")
        print("Number of (augmented) good witnesses as input to the formula extraction process:", n_good_witnesses, " while the unique serial numbers are:", len(unique_good_witnesses_serial_numbers))
        print("Maximum number of false positive traces allowed for a solution (floor of):", n_good_witnesses*EXTRACT_STL.maxfar)

        distinct_els_encountered = {} # for each unit, it keeps all distinct elements seen so far, together with their early stopping fitnesses
        for unit in list(fail_traces.keys()):
            distinct_els_encountered[unit] = {} # the internal map has key formula string, and the value is a couple (individual, fitness)

        # here I put all elements that during the search are discarded from the population, keeping the most recent, up to three times pop size
        # the rationale is that, when doing crossover, I can pick the second individual from the current population, or this reservoir
        discarded_elements = deque([], maxlen=3*EXTRACT_STL.extraction_num_individuals) 

        # These dictionaries allow to save results for previously witnesses formulas (and its reference unit)
        EXTRACT_STL.formula_unit_map_failure_overall_accuracy = {} # with respect to the failure trace and its augmentations (both training and early stopping)
        EXTRACT_STL.formula_unit_map_failure_training_robustness = {} # with respect to the failure trace and its augmentations 
        EXTRACT_STL.formula_unit_map_failure_early_stopping_robustness = {} # with respect to the failure trace and its augmentations 
        EXTRACT_STL.formula_unit_map_non_working_on_original_trace = {} # with respect to the failure trace and its augmentations 
        EXTRACT_STL.formula_unit_map_early_stopping_good_witnesses_score = {} # with respect to the early stopping good witnesses 
        EXTRACT_STL.formula_unit_map_training_good_witnesses_score = {} # with respect to the training good witnesses
        EXTRACT_STL.formula_unit_map_overall_far = {} # with respect to both the training and the early stopping good witnesses

        seed_all_stuff(42) # fixed seed to split the training set into an even further training + early stopping
        early_stopping_good_witnesses_unique_serial_numbers = random.sample(unique_good_witnesses_serial_numbers, EXTRACT_STL.num_good_witnesses_early_stopping)
        tempgood_mask = np.isin(good_witnesses_serial_numbers, early_stopping_good_witnesses_unique_serial_numbers)
        EXTRACT_STL.early_stopping_good_witnesses_all_serial_numbers = good_witnesses_serial_numbers[tempgood_mask]
        tempgood_positions = np.where(tempgood_mask)[0]
        training_good_witnesses_unique_serial_numbers = [x for x in unique_good_witnesses_serial_numbers if x not in early_stopping_good_witnesses_unique_serial_numbers]

        seed_all_stuff(alg_seed) # seeding the extraction process with the input seed
        EXTRACT_STL.extraction_bootstrap_seed = int(alg_seed)

        print("Average number of formulas for each failure unit", round(EXTRACT_STL.extraction_num_individuals/len(list(fail_traces.keys())),2))
        if round(EXTRACT_STL.extraction_num_individuals / len(list(fail_traces.keys())), 2) < 1:
            raise ValueError("Cannot have a number of individuals smaller than the batch size")
        print("Number of augmented failure traces used for the early stopping set (other than the original one):", EXTRACT_STL.num_failures_early_stopping)
        print("Number of augmented failure traces used for the training set (other than the original one):", len(fail_traces[list(fail_traces.keys())[0]]) - EXTRACT_STL.num_failures_early_stopping - 1)
        print("Number of distinct serial numbers of reference good witnesses used for the early stopping set:", len(early_stopping_good_witnesses_unique_serial_numbers))
        print("Number of distinct serial numbers of reference good witnesses used for the training set:", len(training_good_witnesses_unique_serial_numbers))
        print("Number of elements considered for the tail averages within the fitness function:", \
              max(1, math.ceil(EXTRACT_STL.extraction_margin_frac_elements * len(fail_traces[list(fail_traces.keys())[0]]))), "(failure)", \
              max(1, math.ceil(EXTRACT_STL.extraction_margin_frac_elements * len(tempgood_positions))), "(early stopping good traces)", \
              max(1, math.ceil(EXTRACT_STL.extraction_margin_frac_elements * np.sum(np.isin(good_witnesses_serial_numbers, training_good_witnesses_unique_serial_numbers)))), "(training good traces)") 
        print("")

        max_good_length = np.max(good_witnesses_lengths)


        def build_padded_good_witnesses_tensor(witness_positions):
            n_witnesses = len(witness_positions)
            n_signals = len(EXTRACT_STL.signal_columns)
            padded = np.full((n_witnesses, max_good_length, n_signals), np.nan, dtype=numpy_float_precision)
            paddings = np.empty(n_witnesses, dtype=numpy_int_precision)

            for i, pos in enumerate(witness_positions):
                np_array = good_witness_traces_np[pos]
                t_len = np_array.shape[0]
                padded[i, :t_len, :] = np_array
                paddings[i] = t_len

            return (
                torch.from_numpy(padded).to(device=device, dtype=torch_float_precision),
                torch.from_numpy(paddings).to(device=device, dtype=torch_int_precision),
            )

        ##### Assembling the Torch tensor for the early stopping good witnesses
        EXTRACT_STL.good_witnesses_early_stopping, EXTRACT_STL.start_paddings_early_stop = build_padded_good_witnesses_tensor(tempgood_positions)
        with torch.no_grad():
            EXTRACT_STL.parser = Lark(EXTRACT_STL.stl_grammar, parser='lalr', transformer=EXTRACT_STL.STLTransformer())
        ##### Finished assembling the Torch tensor for the early stopping good witnesses   

        
        # Assembling the Torch tensor for failure traces (training and ealy stopping); in both sets these are augmentations of the failure trace (+ the latter), assumed to all have the same length
        if len(fail_traces[list(fail_traces.keys())[0]]) > 1:
            failure_es_indexes = np.random.choice(range(1,len(fail_traces[list(fail_traces.keys())[0]])), size=EXTRACT_STL.num_failures_early_stopping, replace=False)
        else:
            failure_es_indexes = []

        EXTRACT_STL.fail_traces_training = {}
        EXTRACT_STL.fail_traces_all_concat = {}
        for unit in fail_traces.keys():   
            temp_traces_training = []
            temp_traces_early_stopping = []
            for i_trace, trace in enumerate(fail_traces[unit]):
                if i_trace == 0:
                    # The original trace goes in both sets
                    temp_traces_training.append(trace[EXTRACT_STL.signal_columns])
                    temp_traces_early_stopping.append(trace[EXTRACT_STL.signal_columns])
                else:
                    if i_trace in failure_es_indexes:
                        temp_traces_early_stopping.append(trace[EXTRACT_STL.signal_columns])
                    else:
                        temp_traces_training.append(trace[EXTRACT_STL.signal_columns])
            train_np = np.asarray(temp_traces_training, dtype=numpy_float_precision)
            early_stop_np = np.asarray(temp_traces_early_stopping, dtype=numpy_float_precision)
            all_concat_np = np.concatenate((train_np, early_stop_np), axis=0)
            EXTRACT_STL.fail_traces_all_concat[unit] = torch.from_numpy(all_concat_np).to(device=device, dtype=torch_float_precision)
            n_train = train_np.shape[0]
            EXTRACT_STL.fail_traces_training[unit] = EXTRACT_STL.fail_traces_all_concat[unit][:n_train]

        list_early_stopping_score = [] # used to keep track of the values for the early stopping: mean([best element for each failure unit])
            
        
        t_len = min(EXTRACT_STL.fail_traces_training[unit].shape[1] for unit in EXTRACT_STL.fail_traces_training.keys())      


        # Code used to retarget tht warm warm start individuals to the new batch (if there are any)
        def retarget_formula_for_batch(root_formula, target_unit):
            root_formula.parent_formula = None
            stack = [root_formula]
            while len(stack) > 0:
                node = stack.pop()
                node.fail_unit = target_unit
                node.max_trace_length = t_len
                node.scaler = scl

                if node.left_bound is not None or node.right_bound is not None:
                    assert node.left_bound is not None and node.right_bound is not None
                    lb = min(t_len - 1, max(0, int(node.left_bound)))
                    rb = min(t_len - 1, max(0, int(node.right_bound)))
                    if lb > rb:
                        lb, rb = rb, lb
                    node.left_bound = lb
                    node.right_bound = rb

                if isinstance(node.left_subformula, EXTRACT_STL.Formula):
                    node.left_subformula.parent_formula = node
                    stack.append(node.left_subformula)
                if isinstance(node.right_subformula, EXTRACT_STL.Formula):
                    node.right_subformula.parent_formula = node
                    stack.append(node.right_subformula)


        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
    
            g = 0 # variable keeping track of the number of generation

            ##### Assembling the Torch tensor for the training good witnesses
            tempgood_mask = np.isin(good_witnesses_serial_numbers, training_good_witnesses_unique_serial_numbers)
            EXTRACT_STL.training_good_witnesses_all_serial_numbers = good_witnesses_serial_numbers[tempgood_mask]
            tempgood_positions = np.where(tempgood_mask)[0]

            EXTRACT_STL.good_witnesses_training, EXTRACT_STL.start_paddings_good = build_padded_good_witnesses_tensor(tempgood_positions)
            
            # The following lines are precomputations needed to speed up get_bootstrap_lcb()
            EXTRACT_STL.unique_training_good_witnesses_all_serial_numbers = np.unique(EXTRACT_STL.training_good_witnesses_all_serial_numbers)  
            EXTRACT_STL.unique_early_stopping_good_witnesses_all_serial_numbers = np.unique(EXTRACT_STL.early_stopping_good_witnesses_all_serial_numbers)
            EXTRACT_STL.serial_to_indices_training = {serial: np.where(EXTRACT_STL.training_good_witnesses_all_serial_numbers == serial)[0] for serial in EXTRACT_STL.unique_training_good_witnesses_all_serial_numbers}
            EXTRACT_STL.serial_to_indices_early_stopping = {serial: np.where(EXTRACT_STL.early_stopping_good_witnesses_all_serial_numbers == serial)[0] for serial in EXTRACT_STL.unique_early_stopping_good_witnesses_all_serial_numbers}
            EXTRACT_STL.bootstrap_blocks_training = np.empty(len(EXTRACT_STL.unique_training_good_witnesses_all_serial_numbers), dtype=object)
            for i, serial in enumerate(EXTRACT_STL.unique_training_good_witnesses_all_serial_numbers):
                EXTRACT_STL.bootstrap_blocks_training[i] = EXTRACT_STL.serial_to_indices_training[serial]
            EXTRACT_STL.bootstrap_blocks_early_stopping = np.empty(len(EXTRACT_STL.unique_early_stopping_good_witnesses_all_serial_numbers), dtype=object)
            for i, serial in enumerate(EXTRACT_STL.unique_early_stopping_good_witnesses_all_serial_numbers):
                EXTRACT_STL.bootstrap_blocks_early_stopping[i] = EXTRACT_STL.serial_to_indices_early_stopping[serial]
            
            ##### Finished assembling the Torch tensor for the training good witnesses


            # Generating the initial population.
            # If available, warm-start from best formulas of the previous extraction run and remap them to this batch units.
            pop = []
            if warm_start_formulas is not None and len(warm_start_formulas) > 0:
                available_units = list(EXTRACT_STL.fail_traces_training.keys())
                n_candidates = min(len(warm_start_formulas), EXTRACT_STL.extraction_num_individuals)
                for i_cand in range(n_candidates):
                    candidate = copy.deepcopy(warm_start_formulas[i_cand])
                    target_unit = available_units[i_cand % len(available_units)]
                    retarget_formula_for_batch(candidate, target_unit)
                    is_consistent, reason = candidate.check_formula_consistency(candidate.max_trace_length, candidate.fail_unit)
                    if is_consistent:
                        pop.append(candidate)
                    else:
                        print("WARNING: discarded warm-start formula due to inconsistency:", reason)


            # units_for_pop_init allows to make sure that each fail unit has at least one dedicated element in the population
            units_with_formulas = set(ind.fail_unit for ind in pop)
            EXTRACT_STL.units_for_pop_init = [u for u in EXTRACT_STL.fail_traces_training.keys() if u not in units_with_formulas]
            remaining_slots = EXTRACT_STL.extraction_num_individuals - len(pop)
            n_uniform = int(math.ceil(remaining_slots / 2))
            n_biased = remaining_slots - n_uniform

            for _ in range(n_uniform):
                formula = EXTRACT_STL.create_new_individual(EXTRACT_STL.signal_columns, None, t_len, scl, new_base=True)
                pop.append(formula)
            for _ in range(n_biased):
                formula = EXTRACT_STL.create_new_individual(EXTRACT_STL.signal_columns, None, t_len, scl, new_base=True, feature_sampling_distribution=feature_sampling_distribution)
                pop.append(formula)
            assert len(EXTRACT_STL.units_for_pop_init) == 0

            unit_map_numinstances = {}
            for unit in EXTRACT_STL.fail_traces_training.keys():
                unit_inds = [ind for ind in pop if ind.fail_unit == unit]
                assert len(unit_inds) > 0
                unit_map_numinstances[unit] = len(unit_inds)

            for i_ind, ind in enumerate(pop):
                is_consistent, reason = ind.check_formula_consistency(ind.max_trace_length, ind.fail_unit)
                if not is_consistent:
                    assert False, "inconsistent formula " + str(i_ind) + "  " + str(ind) + " :: " + str(reason)

            # Optimizing the constants for the elements in the initial population
            optimization_candidates = []
            optimization_candidates_indexes = []
            for i, el in enumerate(pop):
                if el.something_to_optimize():
                    optimization_candidates.append(el)
                    optimization_candidates_indexes.append(i)
            for i in range(len(optimization_candidates)):
                new_ind = EXTRACT_STL.optimize_constants(optimization_candidates[i])
                new_ind_index = optimization_candidates_indexes[i]
                pop[new_ind_index] = new_ind

            # Evaluating the initial population over failure and good traces, both training and early stopping ones
            fitnesses = self.evalIndividual(pop) 
            
            for ind, fit in zip(pop, fitnesses):
                assert np.isfinite(fit['overall_acc']) and np.isfinite(fit['fitness_failure_training']) and np.isfinite(fit['fitness_failure_early_stopping']) and np.isfinite(fit['fitness_good_training']) and np.isfinite(fit['fitness_good_early_stopping'])
                ind.fitness_elements = (np.nan_to_num(fit['fitness_failure_training'],0), np.nan_to_num(fit['fitness_good_training']))   # robustness margin on failure traces and training good traces
                ind.overall_accuracy = np.nan_to_num(fit['overall_acc'],0)
                ind.non_working_on_original_trace = fit['non_working_on_original_trace']
                ind.early_stopping_score_elements = (np.nan_to_num(fit['fitness_failure_early_stopping'],0), np.nan_to_num(fit['fitness_good_early_stopping']))
                ind.overall_far = fit['overall_far']
                formula_string = str(ind)
                EXTRACT_STL.formula_unit_map_failure_overall_accuracy[formula_string + "_" + ind.fail_unit] = np.nan_to_num(fit['overall_acc'],0)
                EXTRACT_STL.formula_unit_map_failure_training_robustness[formula_string + "_" + ind.fail_unit] = np.nan_to_num(fit['fitness_failure_training'],0)
                EXTRACT_STL.formula_unit_map_failure_early_stopping_robustness[formula_string + "_" + ind.fail_unit] = np.nan_to_num(fit['fitness_failure_early_stopping'],0)
                EXTRACT_STL.formula_unit_map_non_working_on_original_trace[formula_string + "_" + ind.fail_unit] = fit['non_working_on_original_trace']
                EXTRACT_STL.formula_unit_map_early_stopping_good_witnesses_score[formula_string] = fit['fitness_good_early_stopping']
                EXTRACT_STL.formula_unit_map_training_good_witnesses_score[formula_string] = fit['fitness_good_training']
                EXTRACT_STL.formula_unit_map_overall_far[formula_string] = fit['overall_far']


            # Tracking distinct elements encountered for each failure unit
            for ind in pop:
                if str(ind) not in distinct_els_encountered[ind.fail_unit]:
                    distinct_els_encountered[ind.fail_unit][str(ind)] = (copy.deepcopy(ind), 
                                                                        EXTRACT_STL.fitness_aggregator(ind.fitness_elements[0], ind.fitness_elements[1], mode=EXTRACT_STL.fitness_aggregation_mode),
                                                                        EXTRACT_STL.fitness_aggregator(ind.early_stopping_score_elements[0], ind.early_stopping_score_elements[1], mode=EXTRACT_STL.fitness_aggregation_mode))

            # Best inds according to the training good witnesses
            best_inds = []
            for unit in EXTRACT_STL.fail_traces_training.keys():
                unit_inds = [x for i, x in enumerate(pop) if pop[i].fail_unit == unit]
                unit_inds.sort(key=lambda x: EXTRACT_STL.fitness_aggregator(x.fitness_elements[0],x.fitness_elements[1], mode=EXTRACT_STL.fitness_aggregation_mode), reverse=True)
                best_inds.append(unit_inds[0])

            unique_inds = {}
            for sol in pop:
                unique_inds[str(sol)] = sol

            average_es_score = np.mean([EXTRACT_STL.fitness_aggregator(best_ind.early_stopping_score_elements[0],best_ind.early_stopping_score_elements[1], mode=EXTRACT_STL.fitness_aggregation_mode) for best_ind in best_inds])
            list_early_stopping_score.append(average_es_score)



            # Evolve the population
            for g in tqdm(range(1, EXTRACT_STL.extraction_max_iter)):

                # Clone the selected individuals: this ensures that we don’t use a reference to the individuals but a completely independent instance
                offspring = list(map(copy.deepcopy, pop))

                # Rules to update the offspring: remember that fitness components are both normalized to be between -1 (worst) and 1 (best)
                # Of course, here the training good witnesses are used to guide the choices
                for i in range(len(offspring)):
                    ind = offspring[i]
                    fit_fail, fit_good = ind.fitness_elements
                    coin_flip = np.random.rand()
                    if coin_flip > EXTRACT_STL.extraction_mutpb + EXTRACT_STL.extraction_crosspb:
                        choice_candidates = pop+list(discarded_elements)
                        if fit_fail < 0 and fit_good < 0: # fit_good is reversed as it is returned by evalInd, so it is nice when it is > 0
                            old_ind = copy.deepcopy(ind)
                            ind = ind.perform_negation()
                            if ind.get_height() <= EXTRACT_STL.max_height:
                                offspring[i] = ind
                            else:
                                offspring[i] = EXTRACT_STL.create_new_individual(EXTRACT_STL.signal_columns, old_ind, old_ind.max_trace_length, old_ind.scaler)      
                        elif fit_fail < 0:
                            offspring[i] = ind.generalize(other_formula = copy.deepcopy(np.random.choice(choice_candidates))) # possibly, the argument will not be used
                        elif fit_good < 0:
                            offspring[i] = ind.restrict(other_formula = copy.deepcopy(np.random.choice(choice_candidates))) # possibly, the argument will not be used
                        elif abs(fit_fail) <= abs(fit_good):
                            offspring[i] = ind.generalize(other_formula = copy.deepcopy(np.random.choice(choice_candidates))) # possibly, the argument will not be used
                        elif abs(fit_fail) > abs(fit_good):
                            offspring[i] = ind.restrict(other_formula = copy.deepcopy(np.random.choice(choice_candidates))) # possibly, the argument will not be used
                    elif coin_flip <= EXTRACT_STL.extraction_mutpb:
                        # Generate a new random element, by mutation or by generating a new random individual
                        offspring[i] = EXTRACT_STL.create_new_individual(EXTRACT_STL.signal_columns, copy.deepcopy(offspring[i]), t_len, scl, new_base=False) 
                    else:
                        # Generate a new element by random crossover
                        offspring[i] = EXTRACT_STL.perform_crossover(ind, offspring)


                for i_ind, ind in enumerate(offspring):
                    is_consistent, reason = ind.check_formula_consistency(ind.max_trace_length, ind.fail_unit)
                    if not is_consistent:
                        assert False, "inconsistent formula " + str(i_ind) + "  " + str(ind) + " :: " + str(reason)

                
                optimization_candidates = []
                optimization_candidates_indexes = []
                for i, el in enumerate(offspring):
                    if el.something_to_optimize():
                        optimization_candidates.append(el)
                        optimization_candidates_indexes.append(i)
                for i in range(len(optimization_candidates)):
                    new_ind = EXTRACT_STL.optimize_constants(optimization_candidates[i])
                    new_ind_index = optimization_candidates_indexes[i]
                    offspring[new_ind_index] = new_ind

                
                fitnesses = self.evalIndividual(offspring) 

                        
                for ind, fit in zip(offspring, fitnesses):
                    assert np.isfinite(fit['overall_acc']) and np.isfinite(fit['fitness_failure_training']) and np.isfinite(fit['fitness_failure_early_stopping']) and np.isfinite(fit['fitness_good_training']) and np.isfinite(fit['fitness_good_early_stopping'])
                    ind.fitness_elements = (np.nan_to_num(fit['fitness_failure_training'],0), fit['fitness_good_training'])    # robustness margin on failure traces and training good traces
                    ind.overall_accuracy = np.nan_to_num(fit['overall_acc'],0)
                    ind.non_working_on_original_trace = fit['non_working_on_original_trace']
                    ind.early_stopping_score_elements = (np.nan_to_num(fit['fitness_failure_early_stopping'],0), np.nan_to_num(fit['fitness_good_early_stopping']))
                    ind.overall_far = fit['overall_far']
                    formula_string = str(ind)
                    EXTRACT_STL.formula_unit_map_failure_overall_accuracy[formula_string + "_" + ind.fail_unit] = np.nan_to_num(fit['overall_acc'],0)
                    EXTRACT_STL.formula_unit_map_failure_training_robustness[formula_string + "_" + ind.fail_unit] = np.nan_to_num(fit['fitness_failure_training'],0)
                    EXTRACT_STL.formula_unit_map_failure_early_stopping_robustness[formula_string + "_" + ind.fail_unit] = np.nan_to_num(fit['fitness_failure_early_stopping'],0)
                    EXTRACT_STL.formula_unit_map_non_working_on_original_trace[formula_string + "_" + ind.fail_unit] = fit['non_working_on_original_trace']
                    EXTRACT_STL.formula_unit_map_early_stopping_good_witnesses_score[formula_string] = fit['fitness_good_early_stopping']
                    EXTRACT_STL.formula_unit_map_training_good_witnesses_score[formula_string] = fit['fitness_good_training']
                    EXTRACT_STL.formula_unit_map_overall_far[formula_string] = fit['overall_far']


                # Keeping track of the distinct elements encountered for each failure unit
                for ind in pop+offspring:
                    if str(ind) not in distinct_els_encountered[ind.fail_unit]:
                        distinct_els_encountered[ind.fail_unit][str(ind)] = (copy.deepcopy(ind), 
                                                                            EXTRACT_STL.fitness_aggregator(ind.fitness_elements[0], ind.fitness_elements[1], mode=EXTRACT_STL.fitness_aggregation_mode),
                                                                            EXTRACT_STL.fitness_aggregator(ind.early_stopping_score_elements[0], ind.early_stopping_score_elements[1], mode=EXTRACT_STL.fitness_aggregation_mode))
                

                # Select the next generation individuals, having the same size as the previous generation
                offspring, discarded = EXTRACT_STL.select_individuals(pop+offspring, unit_map_numinstances)
                assert len(offspring) == len(pop), str(len(offspring)) + "    " + str(len(pop))
                for unit in EXTRACT_STL.fail_traces_training.keys():
                    assert unit_map_numinstances[unit] == len([x for x in offspring if x.fail_unit == unit]), str(unit_map_numinstances[unit]) + "    "  + str(len([x for x in offspring if x.fail_unit == unit]))
                # Finally, replace the old population by the offspring, composed of some elements of the old population and some new elements
                pop[:] = copy.deepcopy(offspring)
                discarded_elements.extend(copy.deepcopy(discarded))


                # Best inds according to the training good witnesses
                best_inds = []
                for unit in EXTRACT_STL.fail_traces_training.keys():
                    unit_inds = [x for i, x in enumerate(pop) if pop[i].fail_unit == unit]
                    unit_inds.sort(key=lambda x: EXTRACT_STL.fitness_aggregator(x.fitness_elements[0],x.fitness_elements[1], mode=EXTRACT_STL.fitness_aggregation_mode), reverse=True)
                    best_inds.append(unit_inds[0])

                unique_inds = {}
                for sol in pop:
                    unique_inds[str(sol)] = sol

                average_es_score = np.mean([EXTRACT_STL.fitness_aggregator(best_ind.early_stopping_score_elements[0],best_ind.early_stopping_score_elements[1], mode=EXTRACT_STL.fitness_aggregation_mode) for best_ind in best_inds])
                list_early_stopping_score.append(average_es_score)
          
                
                
                # Early stopping conditions
                w = EXTRACT_STL.extraction_patience
                eps = EXTRACT_STL.early_stopping_epsilon
                scores = np.asarray(list_early_stopping_score, dtype=numpy_float_precision)
                # global best so far at each generation
                best_so_far = np.maximum.accumulate(scores)
                if g >= w:
                    if best_so_far[g] <= best_so_far[g - w] + eps:
                        print("Stopping: no meaningful improvement for patience gens.", best_so_far[g], best_so_far[g - w])
                        break
        

            ### End of the evolutionary part
            print("Now exctracting the best formula for each unit...")


            # For each failure unit return the (hopefully) best element. To do that:
            # Filter out all elements not satisfying quality criteria 
            # Among the remaining ones, filter out the individuals which are dominated by others (according to training and validation fitness)
            # Finally, take the element with the highest hypervolume (according to the training and validation fitness)
            def pareto_front(points):
                non_dominated = []
                for p in points:
                    _, f1, f2 = p
                    dominated = False
                    for q in points:
                        if q is p:
                            continue
                        _, g1, g2 = q
                        # q dominates p
                        if (g1 >= f1 and g2 >= f2) and (g1 > f1 or g2 > f2):
                            dominated = True
                            break
                    if not dominated:
                        non_dominated.append(p)
                return non_dominated
            
            def argmax_hv(points):
                # points are (id, fit1, fit2); assumes 0 <= fit <= 1
                # if picking a single element by hypervolume with reference at (0,0) (maximize both), then a point (f1,f2) has hypervolume f1*f2
                # if equivalent f1*f2, then prefer smaller element height
                return max(points, key=lambda x: (x[1] * x[2], -x[0].get_height()))

            accs = []
            fars = []
            formulas = []
            formulas_denorm = []
            formulas_fail_unit = []
            formula_objects = []
            for unit in EXTRACT_STL.fail_traces_training.keys():
                unit_inds = list(distinct_els_encountered[unit].values()) # (element, training fitness, validation fitness)
                unit_inds = [x for x in unit_inds if x[0].overall_accuracy >= EXTRACT_STL.minacc and x[0].overall_far <= EXTRACT_STL.maxfar and not(x[0].non_working_on_original_trace)]
                unit_inds = pareto_front(unit_inds)
                if len(unit_inds) > 0:
                    best_ind = argmax_hv(unit_inds)[0]
                    formula_objects.append(copy.deepcopy(best_ind))
                    formulas.append(str(best_ind))
                    formulas_denorm.append(best_ind.get_denormalized_formula())
                    accs.append(best_ind.overall_accuracy)
                    fars.append(best_ind.overall_far)
                    formulas_fail_unit.append(best_ind.fail_unit)
                else:
                    print("WARNING: no formula extracted for the unit", unit)

            return accs, fars, formulas, formulas_denorm, formulas_fail_unit, formula_objects, g+1




class ExtractionOperatorConfigurationWarning(UserWarning):
    """Warning raised for permissive but potentially limiting operator selections."""


def analyze_extraction_operator_configuration():
    """Describe search limitations implied by the active operator selection."""
    extraction_operators = EXTRACT_STL.extraction_operators

    def atomic_formula():
        formula = EXTRACT_STL.Formula(2, None, '>=', None, None, 'signal', '0.5', None)
        formula.fail_unit = 'operator_configuration_analysis'
        return formula

    def unary_formula(operator, bounded=False):
        child = atomic_formula()
        left_bound, right_bound = (1, 1) if bounded else (None, None)
        formula = EXTRACT_STL.Formula(
            2, None, operator, left_bound, right_bound, child, None, None
        )
        child.parent_formula = formula
        formula.fail_unit = child.fail_unit
        return formula

    def binary_formula(operator, bounded=False):
        left_child = atomic_formula()
        right_child = atomic_formula()
        left_bound, right_bound = (1, 1) if bounded else (None, None)
        formula = EXTRACT_STL.Formula(
            2,
            None,
            operator,
            left_bound,
            right_bound,
            left_child,
            right_child,
            None,
        )
        left_child.parent_formula = formula
        right_child.parent_formula = formula
        formula.fail_unit = left_child.fail_unit
        return formula

    issues = []
    reachable_formulas = [('atomic comparisons', atomic_formula())]
    if 'a' in extraction_operators:
        reachable_formulas.append(('and formulas', binary_formula('and')))
    if 'o' in extraction_operators:
        reachable_formulas.append(('or formulas', binary_formula('or')))
    if 'i' in extraction_operators:
        reachable_formulas.append(('implication formulas', binary_formula('->')))
    if 'n' in extraction_operators:
        reachable_formulas.append(('negated formulas', unary_formula('not')))
    if 'H' in extraction_operators:
        reachable_formulas.append(('unbounded historically formulas', unary_formula('historically')))
        if 'I' in extraction_operators:
            reachable_formulas.append(('bounded historically formulas', unary_formula('historically', bounded=True)))
    if 'O' in extraction_operators:
        reachable_formulas.append(('unbounded once formulas', unary_formula('once')))
        if 'I' in extraction_operators:
            reachable_formulas.append(('bounded once formulas', unary_formula('once', bounded=True)))
    if 'S' in extraction_operators and 'O' in extraction_operators:
        reachable_formulas.append(('unbounded since formulas', binary_formula('since')))
        if 'I' in extraction_operators:
            reachable_formulas.append(('bounded since formulas', binary_formula('since', bounded=True)))

    for formula_label, formula in reachable_formulas:
        if len(formula.get_applicable_rewrites('restriction')) == 0:
            issues.append(
                f"{formula_label} have no applicable restriction rewrites; "
                "restriction requests will be no-ops"
            )
        if len(formula.get_applicable_rewrites('generalization')) == 0:
            issues.append(
                f"{formula_label} have no applicable generalization rewrites; "
                "generalization requests will be no-ops"
            )

    if 'S' in extraction_operators and 'O' not in extraction_operators:
        issues.append(
            "`S` is enabled but since formulas are unreachable because `O` is disabled"
        )
    if 'I' in extraction_operators and not ({'H', 'O'} & set(extraction_operators)): # note: since is reachable only through O
        issues.append(
            "`I` is enabled but no reachable temporal operator can receive interval bounds"
        )
    return issues


def warn_about_extraction_operator_configuration():
    extraction_operators = EXTRACT_STL.extraction_operators
    for issue in analyze_extraction_operator_configuration():
        warnings.warn(
            f"Potential search limitation for extraction_operators={extraction_operators!r}: {issue}.",
            ExtractionOperatorConfigurationWarning,
            stacklevel=2,
        )





###################################### Begin of: MONITOR utility functions 

def get_unit_trace(source, unit):
    return source.loc[source.serial_number==unit].sort_values('date')


        
def get_augmented_traces(source, unit, t, seed, n_augs_in, sensor_columns, noise_scale=0.01, noise_kind=None): # BEWARE: different from the LTL version
    
    traces_data=[]
    
    trace = source.loc[source.serial_number==unit].sort_values('date')

    disc_t = trace.copy()

    traces_data += [disc_t.iloc[0:t+1]]

    noise_probs = noise_kind.split(',')
    noise_prob_gaussian = float(noise_probs[0])
    noise_prob_drift = float(noise_probs[1])
    noise_prob_warp = float(noise_probs[2])
    if not 0 <= noise_prob_gaussian <= 1:
        raise ValueError("Gaussian noise probability must be in [0, 1]")
    if not 0 <= noise_prob_drift <= 1:
        raise ValueError("Drift noise probability must be in [0, 1]")
    if not 0 <= noise_prob_warp <= 1:
        raise ValueError("Warp noise probability must be in [0, 1]")

    for i in range(n_augs_in):
        if noise_prob_gaussian + noise_prob_drift + noise_prob_warp <= 0:
            raise ValueError(
                "Cannot produce augmented traces without any kind of perturbation; adjust probabilities"
            )

        unit_data = trace.copy()
        unit_ts=unit_data[sensor_columns].values
    
        base_seed = seed + int.from_bytes(str(unit).encode('utf-8'), "little") % 1_000_000 + i
        
        augmenters = []

        # 1) Additive Gaussian noise
        if noise_prob_gaussian > 0:
            aug_noise = AddNoise(
                distr="gaussian",
                scale=noise_scale,          # e.g. 0.01
                kind="additive",
                seed=base_seed,
            ) @ noise_prob_gaussian
            augmenters.append(aug_noise)

        # 2) Smooth drift
        if noise_prob_drift > 0:
            aug_drift = Drift(
                max_drift=0.02,
                n_drift_points=3,
                kind="additive",
                seed=base_seed + 1,
            ) @ noise_prob_drift
            augmenters.append(aug_drift)

        # 3) Mild time warp
        if noise_prob_warp > 0:
            aug_warp = TimeWarp(
                n_speed_change=4,
                max_speed_ratio=1.2,
                seed=base_seed + 2,
            ) @ noise_prob_warp
            augmenters.append(aug_warp)

        # Now combine them with `+`, if any exist
        if len(augmenters) == 0:
            assert False, "This cannot happen."
        elif len(augmenters) == 1:
            augmenter = augmenters[0]
        else:
            augmenter = reduce(add, augmenters)
        

        unit_data[sensor_columns] = clip_normalized_signal_array(augmenter.augment(unit_ts.T).T)


        traces_data+=[unit_data.iloc[0:t+1]]
    return traces_data


def assert_temporal_bounds_well_formed(formula):
    temporal_bounds_pattern = re.compile(r"\b(?:once|historically|since)\s*\[\s*([^:\]]+)\s*:\s*([^\]]+)\s*\]")
    for match in temporal_bounds_pattern.finditer(formula):
        left_bound_text = match.group(1).strip()
        right_bound_text = match.group(2).strip()
        bounds_text = match.group(0)
        assert re.fullmatch(r"[+-]?\d+", left_bound_text) is not None, f"Temporal bounds must be integers: {bounds_text}"
        assert re.fullmatch(r"[+-]?\d+", right_bound_text) is not None, f"Temporal bounds must be integers: {bounds_text}"
        left_bound = int(left_bound_text)
        right_bound = int(right_bound_text)
        assert left_bound >= 0 and right_bound >= 0, f"Temporal bounds must be nonnegative: [{left_bound}:{right_bound}]"
        assert left_bound <= right_bound, f"Temporal bounds must be ordered: [{left_bound}:{right_bound}]"

def get_offline_monitor(formula, sensor_columns, column_types):
    spec = rtamt.StlDiscreteTimeOfflineSpecification()
    formula = re.sub(r'(\[[0-9:]*)\.([0-9]+)',  r'\1', formula)
    # Preserve strong-previous semantics across RTAMT versions by expressing
    # yesterday through the equivalent bounded-once formula.
    formula = re.sub(r'\byesterday\s*\(', 'once[1:1](', formula)
    assert_temporal_bounds_well_formed(formula)
    for c in sensor_columns:
        spec.declare_var(c, column_types[c])
    spec.spec = formula

    try: # cannot remove the horizon calculation, even if not used and always zero for past formula, for otherwise RTAMT does not work
        spec.parse()
        h = StlHorizon()
        for s in spec.ast.specs:
            horizon = h.visit(s, None)

    except rtamt.RTAMTException as err:
        print('RTAMT Exception: {}'.format(err))
        return None

    assert float(horizon).is_integer()
    spec.h = int(horizon)
    
    return spec


def test_formula_offline_extended(arg):
    spec, trace_data = arg
    rob = np.array(evaluate_spec(spec, trace_data), dtype=numpy_float_precision)
    assert len(rob) == len(trace_data['time']), str(len(rob)) + " " + str(len(trace_data['time'])) 
    rob = np.nan_to_num(rob, posinf = 1, neginf = -1)
    t_first = np.argmax(rob >= 0)
    rob_first = rob[t_first]
    max_rob = np.nanmax(rob)
    return t_first, rob_first, max_rob, rob


# function that acts as wrapper for monitoring call, as rtamt does not work with traces of len 1
#to overcome this, we add a fake temporal instant in such case (this is automatically ignore by rtmat, which will return a rob vector of len 1)
def evaluate_spec(spec, trace_data):
    trace_length = len(trace_data['time'])
    assert trace_length > 0, "RTAMT evaluation expects non-empty traces"
    for signal_name, signal_values in trace_data.items():
        assert signal_name == 'time' or len(signal_values) == trace_length, f"Trace signal {signal_name} length does not match time length"
    trace_data_temp = trace_data.copy()
    if len(trace_data_temp['time']) == 1:
        trace_data_temp['time'] = [0,0]
    robs = spec.evaluate(trace_data_temp)
    robs = np.asarray([r[1] for r in robs], dtype=numpy_float_precision)
    finite_indexes = np.isfinite(robs)
    if np.sum(finite_indexes) > 0:
        if np.max(np.abs(robs[finite_indexes])) > 1.1:
            print("Robustness out of [-1,1] bounds", np.max(np.abs(robs[finite_indexes])), spec)
        robs[finite_indexes] =  np.clip(robs[finite_indexes], -1, 1)
    return robs
    
###################################### End of: MONITOR utility functions 





####################################################################################################
# Train the framework
####################################################################################################

def train_process(args):
    
    seed = args[0]
    # training traces
    data = args[1]
    # how many bootstrap samples to consider to calculate the fitness
    extraction_boostrap_samples = args[2] 
    # param to allow mulitple iteration of the framework over the same trainset
    num_epochs = args[3]
    # technical stuff
    save_folder = args[4]
    dataset_name = args[5]
    output_pickle_file_suffix = args[6]
    # number of time to which augment each training trace
    n_augs_failure = args[7]
    # technical stuff
    sensor_columns = args[8]
    gp_instance = args[9]
    # hyperparams of the formula extraction process
    extraction_max_iter = args[10]
    extraction_num_individuals = args[11]
    extraction_mutpb = args[12]
    # max FAR that a formula shall have to be returned from the formula extraction process 
    extraction_max_far = args[13]
    # min accuracy that a formula shall have to be returned from the formula extraction process
    extraction_min_accuracy = args[14]
    # technical stuff
    column_types = args[15]
    # traces to consider for evaluation purposes
    val_traces = args[16]
    # noise for data augmentation, which applies to plain traces as well as bad and good ones
    noise_scale = args[17]
    noise_kind = args[18]
    # how many agumented traces to get for each bad and good trace (work in both modes)
    n_augs_good = args[19]
    batch_size = args[20]
    #
    extraction_crosspb = args[21]
    extraction_margin_frac_elements = args[22]
    #
    seed_number_param = args[23]
    #
    extraction_early_stopping_frac = args[24]
    worst_fitness_aggregation_weight = args[25]
    extraction_operators = args[26]
    extraction_max_good_witnesses = args[27]


    # Initialize framework performance values to allow the logging even if no properties are extracted at the beginning
    precision_train = 0
    far_train = 0
    recall_train = 0
    f1_score_train = 0
    precision_val = 0
    far_val = 0
    recall_val = 0
    f1_score_val = 0
    train_p_stat_ok_recognized = -1
    train_p_stat = -1
    val_p_stat_ok_recognized = -1
    val_p_stat = -1
    tp_val = 0
    tn_val = 0
    fp_val = 0
    fn_val = 0

    EXTRACT_STL.hyperparams = {
                                'dataset_name': dataset_name,
                                'output_file_suffix': output_pickle_file_suffix,
                                'which_seed': seed_number_param,
                                'num_epochs': num_epochs,
                                'batch_size': batch_size, 
                                #
                                'extraction_num_individuals': extraction_num_individuals, 
                                'extraction_max_iter': extraction_max_iter, 
                                'extraction_patience': EXTRACT_STL.extraction_patience,
                                'extraction_early_stopping_frac': extraction_early_stopping_frac,
                                'extraction_boostrap_samples':extraction_boostrap_samples,
                                'extraction_lambda_lcb': EXTRACT_STL.extraction_lambda_lcb,
                                'extraction_max_far': extraction_max_far, 
                                'extraction_min_max_height': EXTRACT_STL.min_max_height,
                                'extraction_min_accuracy': extraction_min_accuracy, 
                                'extraction_mutpb': extraction_mutpb, 
                                'extraction_crosspb': extraction_crosspb,
                                'extraction_margin_frac_elements': extraction_margin_frac_elements,
                                'extraction_selection_mode': selection_mode,
                                'extraction_constants_opti_iterations': opti_iterations, 
                                'extraction_worst_fitness_aggregation_weight': worst_fitness_aggregation_weight,
                                'extraction_operators': extraction_operators,
                                'extraction_max_good_witnesses': extraction_max_good_witnesses,
                                #
                                'n_augs_failure': n_augs_failure, 
                                'n_augs_good': n_augs_good,
                                'noise_kind': noise_kind, 
                                'noise_scale': noise_scale, 
                                #
                                'float_precision': float_precision,
                                'gpu_chunk_size_time': gpu_chunk_size_time,
                                'gpu_chunk_size_instances': gpu_chunk_size_instances
                            }


    seed_all_stuff(42) # Fixed seed for trace augmentation
    
    start_preprocess = time.time()
    ### BEGIN: preprocessing of the traces
    # Removing training traces of length 1 (if they exist)
    serial_counts = data['serial_number'].value_counts()
    valid_serials = serial_counts[serial_counts > 1].index
    data = data[data['serial_number'].isin(valid_serials)].copy()

    failure_values = set(data["failure"].unique().tolist())
    if failure_values != {0, 1}:
        raise ValueError(
            f"Both failure classes 0 and 1 are required for training; "
            f"found {sorted(failure_values)}"
        )


    print("Setting up traces normalization...")
    scl = MinMaxScaler()
    scl.fit(data[sensor_columns])
    scl.feature_names_in_ = list(sensor_columns)
    normalized_training_data = data.copy()
    normalized_training_data.loc[:, sensor_columns] = scale_and_clip_signal_df(normalized_training_data[sensor_columns], scl)
    # Note: scaler is calculated on the training data, and then applied over the same training data


    print("Assembling (possibly augmented) good traces to be used within the formula extraction process...")
    # Note: augmentations are applied over already normalized data: in this manner, if I add noise 0.1, it has the same effect over all features, since they now have the same scale
    good_serial_numbers = np.unique(normalized_training_data[normalized_training_data["failure"] == 0]['serial_number'].values)
    column_names = list(normalized_training_data.columns)
    numpy_data = normalized_training_data.to_numpy()
    serial_to_indices = {}
    for row_idx, serial_number in enumerate(numpy_data[:, 0]):
        serial_to_indices.setdefault(serial_number, []).append(row_idx)
    good_witnesses_data = pd.DataFrame()
    set_good_aug_worker_state(numpy_data, serial_to_indices, column_names, 42, n_augs_good, sensor_columns, noise_scale, noise_kind)

    try:
        good_witnesses_data_chunk = map_with_process_pool(
            EXTRACT_STL.processes,
            help_augmented_traces_by_serial,
            good_serial_numbers,
        )
    finally:
        clear_good_aug_worker_state()
    good_witnesses_data_frames = []
    trace_id = 0
    for traces in good_witnesses_data_chunk:
        for aug_id, trace_df in enumerate(traces):
            #trace_df = trace_df.copy() # not necessary: it can be used for debug
            trace_df['good_witness_trace_id'] = trace_id
            trace_df['good_witness_aug_id'] = aug_id
            good_witnesses_data_frames.append(trace_df)
            trace_id += 1
    if len(good_witnesses_data_frames) > 0:
        good_witnesses_data = pd.concat(good_witnesses_data_frames, ignore_index=True)
        good_witnesses_data['good_witness_trace_id'] = good_witnesses_data['good_witness_trace_id'].astype(np.int64)
        good_witnesses_data['good_witness_aug_id'] = good_witnesses_data['good_witness_aug_id'].astype(np.int16)
    else:
        raise ValueError("No good witnesses were generated for extraction")


    print("Assembling (possibly augmented) bad traces...")
    # Note: augmentations are applied over already normalized data: in this manner, if I add noise 0.1, it has the same effect over all features, since they now have the same scale
    all_training_unit_map_traces_data = {}
    failure_data = normalized_training_data[normalized_training_data.failure == 1]
    failure_serial_numbers = failure_data['serial_number'].unique()
    failure_numpy_data = failure_data.to_numpy()
    failure_serial_to_indices = {}
    for row_idx, serial_number in enumerate(failure_numpy_data[:, 0]):
        failure_serial_to_indices.setdefault(serial_number, []).append(row_idx)
    set_fail_aug_worker_state(failure_numpy_data, failure_serial_to_indices, column_names, 42, n_augs_failure, sensor_columns, noise_scale, noise_kind)
    try:
        failure_traces_chunk = map_with_process_pool(
            EXTRACT_STL.processes,
            help_augmented_failure_traces_by_serial,
            failure_serial_numbers,
        )
    finally:
        clear_fail_aug_worker_state()
    for unit, traces_data in zip(failure_serial_numbers, failure_traces_chunk):
        all_training_unit_map_traces_data[unit] = traces_data


    print("Sending original (normalized & not augmented) training and validation traces to the GPU...")
    max_length_train = normalized_training_data.groupby('serial_number').size().max()
    max_length_val = val_traces.groupby('serial_number').size().max()

    
    def process_data(data_in, max_length, device, scl, signal_columns, already_normalized=False):
        grouped = data_in.groupby('serial_number', sort=False).indices
        n_units = len(grouped)
        n_signals = len(signal_columns)

        traces_np = np.full((n_units, max_length, n_signals), np.nan, dtype=numpy_float_precision)
        start_paddings = np.empty(n_units, dtype=numpy_int_precision)
        gt = np.empty(n_units, dtype=numpy_int_precision)

        signal_df = data_in[signal_columns]
        failure_values = data_in['failure'].to_numpy(dtype=numpy_int_precision)

        for i, row_indices in enumerate(grouped.values()):
            trace_df = signal_df.iloc[row_indices]
            if already_normalized:
                trace = clip_normalized_signal_array(trace_df.to_numpy(dtype=numpy_float_precision, copy=True))
            else:
                # Keep feature names when calling the scaler to match sklearn checks.
                trace = scale_and_clip_signal_df(trace_df, scl)
            t_len = trace.shape[0]
            traces_np[i, :t_len, :] = trace
            start_paddings[i] = t_len
            gt[i] = failure_values[row_indices[0]]

        traces_tensor = torch.from_numpy(traces_np).to(device=device, dtype=torch_float_precision) # original traces, normalized and padded
        start_paddings_tensor = torch.from_numpy(start_paddings).to(device=device, dtype=torch_int_precision)

        return traces_tensor, start_paddings_tensor, gt

    
    train_traces_tensor, start_paddings_train, train_gt = process_data(normalized_training_data, max_length_train, device, scl, EXTRACT_STL.signal_columns, already_normalized=True)
    val_traces_tensor, start_paddings_val, val_gt = process_data(val_traces, max_length_val, device, scl, EXTRACT_STL.signal_columns)
    # Note: train_traces_tensor and val_traces_tensor are both normalized and clipped to 0,1
    
    fw_stats_val = pd.DataFrame([], columns=['iteration', 'tp', 'fp', 'tn', 'fn', 'p_stat', 'p_stat_ok_recognized'])
    fw_stats_train = pd.DataFrame([], columns=['iteration', 'tp', 'fp', 'tn', 'fn', 'p_stat', 'p_stat_ok_recognized'])
    dts_pool = pd.DataFrame([], columns=['dt_number', 'human_readable_formula', 'formula', 'mon', 'scl', 'num_epoch', 'num_batch', 'formula_fail_unit', 'detection_history'])
    dropped_pool = dts_pool.copy()


    end_preprocess = time.time() - start_preprocess
    print("Data preprocessing performed in", end_preprocess, "seconds\n")
    ### END: preprocessing of the traces


    start_train = time.time()
    
    # Auxiliary functions to be used in a multiprocessing fashion
    with torch.no_grad():
        parser = Lark(EXTRACT_STL.stl_grammar, parser='lalr', transformer=EXTRACT_STL.STLTransformer())
    def eval_all_parser(traces_tensor, paddings):
        if len(dts_pool) > 0:
            # Creating Batman formula
            formula = "BATMAN("
            for j in dts_pool.dt_number.values:
                dt = dts_pool[dts_pool.dt_number==j].iloc[0]
                formula += dt.formula.replace('"', '') + ","
            formula = formula[:-1] + ")"
            # Parsing the formula and calculating robustnesses
            assert 'BATMAN' in formula
            parsed_formula_function = parser.parse(formula) # `formula` is a string
            robs = parsed_formula_function(traces_tensor) # n_formulas x n_traces x length_traces
            assert robs.shape[2] < 9999
            mask = torch.isposinf(robs)
            robs[mask] = 1.0
            mask = torch.isneginf(robs)
            robs[mask] = -1.0        
            # Create mask_max
            time_indices = torch.arange(robs.shape[2], device=robs.device, dtype=torch_int_precision)
            mask_max = time_indices.unsqueeze(0) >= paddings.unsqueeze(1)
            # Expand mask_max to match robs shape
            mask_max_expanded = mask_max.unsqueeze(0).expand(robs.shape[0], -1, -1)
            # Apply the mask to robs
            robs_masked = robs.masked_fill(mask_max_expanded, -torch.inf)
            # Replace NaNs with negative infinity
            mask = torch.isnan(robs_masked)
            robs_masked[mask] = -torch.inf
            # Calculating the final result
            res = (torch.amax(robs_masked, dim=(0,2)).cpu().numpy() >= 0).astype(numpy_int_precision)

            mask = (robs_masked >= 0).to(torch_int_precision)
            indices = torch.argmax(mask, dim=2)
            no_positive_value = ~torch.any(mask, dim=2)
            indices[no_positive_value] = 9999  
            min_indices, _ = torch.min(indices, dim=0)
            min_indices[min_indices == 9999] = -1
            min_indices[min_indices != -1] = paddings[min_indices != -1] - min_indices[min_indices != -1] -1
            
            return res, min_indices.cpu().numpy().astype(numpy_int_precision)

        else:
            return (
                np.zeros(len(traces_tensor), dtype=numpy_int_precision),
                np.full(len(traces_tensor), -1, dtype=numpy_int_precision),
            )



    def determine_cut_points_failure_train_traces():
        # This procedure is applied onto the original training traces, to determine the cut points
        # Note how scaling and clipping is applied before running the monitoring
        unit_map_detection_index = {}
        unit_map_all_detections = {}
        dummy_no_detection = 9999
        for unit in list(data[data.failure == 1].serial_number.unique()):
            unit_map_all_detections[unit] = []
            trace = get_unit_trace(data, unit)
            earliest_detections = [dummy_no_detection] 
            assert len(trace) < dummy_no_detection
            for j in dts_pool.dt_number.values: # dts_pool[dts_pool.formula_fail_unit == unit].dt_number.values: 
                dt = dts_pool[dts_pool.dt_number==j].iloc[0]
                mon = dt['mon']
                pool_scl = dt['scl']
                temp_trace = trace.copy()
                temp_trace[sensor_columns] = scale_and_clip_signal_df(temp_trace[sensor_columns], pool_scl)
                trace_data = {}
                trace_data['time'] = range(len(temp_trace)) #if len(temp_trace)>1 else [0,0]
                trace_data.update({c:temp_trace[c].values.copy() for c in sensor_columns})
                test_res = test_formula_offline_extended((mon, trace_data))[-1]
                eval_formula_outcome = np.max(test_res) >= 0 
                if eval_formula_outcome:
                    max_index = np.argmax(test_res >= 0) # gives me the first occurrence of a triggering of that formula
                    unit_map_all_detections[unit].append((j, len(test_res)-max_index-1))
                    if earliest_detections[0] == dummy_no_detection:
                        earliest_detections = [max_index]
                    else:   
                        earliest_detections.append(max_index)
            unit_map_detection_index[unit] = int(np.min(earliest_detections))
            unit_map_all_detections[unit] = sorted(unit_map_all_detections[unit], key=lambda x: x[1], reverse=True)
        return unit_map_detection_index, unit_map_all_detections
    


    # Function that can be used to clean the pool from redundant formulas (having the same set of activations), keeping just the one with the highest margin robustness among them
    # As input, it takes the reference traces (and their paddings) to consider for the redundancy check
    def clean_pool():
        if len(dts_pool) == 0:
            return dts_pool.iloc[0:0].copy() # no elements from the pool are discarded

        print("Cleaning the monitoring pool...")

        # Collect formulas to drop: given two formulas having the same triggering pattern on the training set, drop the one with the worst margin
        formula_parts = []
        for j in dts_pool.dt_number.values:
            dt = dts_pool[dts_pool.dt_number == j].iloc[0]
            formula_parts.append(dt.formula.replace('"', ''))
        formula = "BATMAN(" + ",".join(formula_parts) + ")"
        assert "BATMAN" in formula

        with torch.no_grad():
            parsed_formula_function = parser.parse(formula)
            robs = parsed_formula_function(train_traces_tensor)  # n_formulas x n_traces x length_traces

        mask = torch.isposinf(robs)
        robs[mask] = 1.0
        mask = torch.isneginf(robs)
        robs[mask] = -1.0

        time_indices = torch.arange(robs.shape[2], device=robs.device, dtype=torch_int_precision)
        mask_max = time_indices.unsqueeze(0) >= start_paddings_train.unsqueeze(1)
        mask_max_expanded = mask_max.unsqueeze(0).expand(robs.shape[0], -1, -1)
        robs_masked = robs.masked_fill(mask_max_expanded, -torch.inf)

        mask = torch.isnan(robs_masked)
        robs_masked[mask] = -torch.inf

        max_robs = torch.amax(robs_masked, dim=2)
        max_robs_np = max_robs.cpu().numpy().astype(numpy_float_precision)
        triggerings = max_robs_np >= 0
        assert np.all(triggerings.any(axis=1)), "Every formula must trigger on at least one trace."
        assert np.all((~triggerings).any(axis=1)), "Every formula must stay inactive on at least one trace."

        neg_robs = np.array(
            [max_robs_np[i, ~triggerings[i]].max() for i in range(max_robs_np.shape[0])],
            dtype=numpy_float_precision,
        )
        assert np.all(neg_robs < 0)
        pos_robs = np.array(
            [max_robs_np[i, triggerings[i]].min() for i in range(max_robs_np.shape[0])],
            dtype=numpy_float_precision,
        )
        assert np.all(pos_robs >= 0)

        scores = np.minimum(pos_robs, -neg_robs)  # For each formula, worst margin across triggering and non-triggering traces (higher is better)

        dt_numbers_order = list(dts_pool.dt_number.values)
        grouped = {}
        for idx, dt_number in enumerate(dt_numbers_order):
            key = triggerings[idx].tobytes()
            grouped.setdefault(key, []).append((scores[idx], dt_number))

        drop_dt_numbers = set()
        for entries in grouped.values():
            entries.sort(key=lambda item: item[0], reverse=True)
            for _, dt_number in entries[1:]:
                drop_dt_numbers.add(dt_number)

        # Sequentially remove formulas that add no unique TPs on the training set. Coverage is
        # recomputed after each removal because formulas are intuitively combined in OR within the pool.
        dedup_kept_indices = [idx for idx, dt_number in enumerate(dt_numbers_order) if dt_number not in drop_dt_numbers]
        triggerings_kept = triggerings[dedup_kept_indices]
        scores_kept = scores[dedup_kept_indices]
        dt_numbers_kept = [dt_numbers_order[idx] for idx in dedup_kept_indices]
        hard_drop_dt_numbers = select_sequential_pool_drops(
            triggerings_kept,
            train_gt,
            scores_kept,
            dt_numbers_kept,
        )

        # Drop all the collected formulas
        drop_dt_numbers.update(hard_drop_dt_numbers)

        removed_rows = dts_pool.iloc[0:0].copy()
        if drop_dt_numbers:
            removed_rows = dts_pool[dts_pool.dt_number.isin(drop_dt_numbers)].copy()
            dts_pool.drop(removed_rows.index, inplace=True)
            dts_pool.reset_index(drop=True, inplace=True)
            dts_pool['dt_number'] = range(len(dts_pool))

        print("  >", len(removed_rows), "formulas dropped from the pool.")
        print("      (exact-activation dedupe:", len(drop_dt_numbers) - len(hard_drop_dt_numbers), ", hard-drop:", len(hard_drop_dt_numbers), ")")
        return removed_rows


    # This is used to extract all occurrences of feature names mentioned in a list of formulas
    def extract_feature_references_from_formulas(formula_objects):
        extracted_refs = []
        for formula_obj in formula_objects:
            for ge_node in formula_obj.get_sensor_change_candidates():
                left_feature = str(ge_node.left_subformula)
                if left_feature in sensor_columns:
                    extracted_refs.append(left_feature)
                right_feature = str(ge_node.right_subformula)
                if right_feature in sensor_columns:
                    extracted_refs.append(right_feature)
        return extracted_refs


    # Given a list of feature names, build the corresponding probability distribution
    def build_feature_sampling_distribution(feature_references):
        if len(feature_references) == 0:
            return None
        col_to_idx = {col: i for i, col in enumerate(sensor_columns)}
        weights = np.zeros(len(sensor_columns), dtype=numpy_float_precision)
        for feature_name in feature_references:
            if feature_name in col_to_idx:
                weights[col_to_idx[feature_name]] += 1.0
        if np.sum(weights) <= 0:
            return None
        return weights / np.sum(weights)



    # Max heights for the formulas to consider in each epoch during the extraction: starting with the smallest ones up to the largest ones
    # Since at the end of each epoch we discard redundant formulas, there is the chance that just smaller ones are kept in the pool
    extraction_heights = [int(round(x)) for x in np.linspace(int(EXTRACT_STL.min_max_height.split(',')[0]), EXTRACT_STL.max_height, num_epochs, dtype=float)]
    print("Attempting extractions with formula heights", extraction_heights, "along the epochs.")


    # Iterate over epochs and batches
    num_units_history = []
    average_trace_length_history = []
    warm_start_formulas = None
    warm_start_feature_references = []
    for epoch in range(num_epochs):
        print("")
        print("Epoch:", epoch+1, "over", num_epochs)

        # Assigning the maximum height to consider during the epoch
        EXTRACT_STL.max_height = extraction_heights[epoch]


        # Determine data to be used in the epoch (let us cut traces based on the pool detections)
        epoch_data = {}
        unit_map_detection_index, unit_map_all_detections = determine_cut_points_failure_train_traces()
        for unit in unit_map_detection_index.keys():
            detection_index = unit_map_detection_index[unit]
            if detection_index >= 2:
                cutted_traces = []
                len_trace_unit = len(all_training_unit_map_traces_data[unit][0])
                offset_cut = 0
                for augtrace in all_training_unit_map_traces_data[unit]:
                    cutted_traces.append(augtrace[augtrace.date < detection_index+1+offset_cut].copy()) # detection index starts from 0, while data.date starts from 1
                epoch_data[unit] = cutted_traces

        
        num_units_history.append(len(epoch_data.keys()))
        print("Number of remaining units per epoch:", num_units_history)

        other_units_data = data[(data.failure == 1) & (~data.serial_number.isin(list(epoch_data.keys())))]
        assert len(other_units_data.serial_number.unique()) == len(all_training_unit_map_traces_data.keys()) - len(epoch_data.keys())
        average_trace_length_history.append(round(np.mean([len(epoch_data[unit][0]) for unit in epoch_data.keys()] + list(other_units_data.groupby('serial_number').count().date.values)),2))
        print("Average traces length per epoch:", average_trace_length_history)

        # determine batches for the epoch
        # batches are fixed: traces are not randomly assigned to them
        epoch_serial_numbers = list(epoch_data.keys())
        batches = []
        for i in range(0, len(epoch_serial_numbers), batch_size):
            batch = epoch_serial_numbers[i:i + batch_size]
            batches.append(batch)


        # Call the genetic algorithm over the batches of (augmented) training units
        for i_batch, batch in enumerate(batches): 
            print("  Batch:", i_batch+1, "over", len(batches), ". We are in epoch", epoch+1, "over a total of", num_epochs)
  
            # we have to build a dict of training traces where the key is the trace unit and the value is the traces data
            unit_map_traces_data = {}
            for unit in batch:
                unit_map_traces_data[unit] = epoch_data[unit]

            
            extraction_start = time.time()

            good_witnesses_data_extraction = good_witnesses_data

            # Now, given max and ratio values, determine how many good witnesses to consider for the early stopping 
            unique_serials_extraction = good_witnesses_data_extraction['serial_number'].unique()
            if len(unique_serials_extraction) < 2:
                raise ValueError("At least two good witnesses are required")
            EXTRACT_STL.num_good_witnesses_early_stopping = int(round(len(unique_serials_extraction)*extraction_early_stopping_frac))
            if EXTRACT_STL.num_good_witnesses_early_stopping == 0:
                EXTRACT_STL.num_good_witnesses_early_stopping = 1
            elif EXTRACT_STL.num_good_witnesses_early_stopping == len(unique_serials_extraction):
                EXTRACT_STL.num_good_witnesses_early_stopping = EXTRACT_STL.num_good_witnesses_early_stopping - 1
            # And here, how many augmented failure traces (the original trace is kept both in training and early stopping sets)
            EXTRACT_STL.num_failures_early_stopping = int(round(n_augs_failure*extraction_early_stopping_frac)) # note that the original failure trace belongs to both sets, always


            # here the extraction algorithm is called with seeding: seed+epoch*len(batches)+i_batch)
            feature_sampling_distribution = build_feature_sampling_distribution(warm_start_feature_references)
            faccuracies, far_gps, formulas, formulas_denorm, formulas_fail_unit, formula_objects, iters_done = gp_instance.run_extract_stl(fail_traces=unit_map_traces_data, scl=scl, alg_seed=seed+epoch*len(batches)+i_batch, 
                                                                                                                                          good_witnesses_extraction=good_witnesses_data_extraction,
                                                                                                                                          warm_start_formulas=warm_start_formulas,
                                                                                                                                          feature_sampling_distribution=feature_sampling_distribution)
            if len(formula_objects) > 0:
                warm_start_formulas = formula_objects
                warm_start_feature_references.extend(extract_feature_references_from_formulas(formula_objects))
            
            print('  Properties extraction performed in ', time.time() - extraction_start, 'secs:')



            if len(formulas) == 0:
                print('no_formulas extracted')
            else:
                print("Formulas extracted:", len(formulas))
                for fidx in range(len(formulas)):

                    formula = formulas[fidx] # formula with normalized constanst. Before applying use the correspoding scaler
                    formula_denorm = formulas_denorm[fidx] # formula where constanst have been de-normalized, to kae the formula trainy interpretable DO NOT USE (NUMERICAL ISSUES)
                    formula_fail_unit = formulas_fail_unit[fidx]
                    detection_history = str(unit_map_all_detections[formula_fail_unit])
                    dts_pool.loc[len(dts_pool), : ] = [len(dts_pool), json.dumps(formula_denorm), json.dumps(formula), 
                                                       get_offline_monitor(formula, sensor_columns, column_types), scl, epoch, i_batch, formula_fail_unit, detection_history]



            # If this was the last batch of the epoch, then attempt a cleanup of the pool, to remove redundant formulas keeping the most robust one among them, as judged on the whole, uncutted, training set
            if i_batch == len(batches) - 1:
                tmp_dropped_pool = clean_pool()
                dropped_pool = pd.concat([dropped_pool, tmp_dropped_pool])


            if len(formulas) > 0 or i_batch == len(batches) - 1:
                # update performance metrics if you extracted any formulas or if this was the last batch of the epoch
                print("Updating performance metrics...")

                # Note: here, for simplicity, we test traces for the first time instant in which a formula's robustness is >= 0; this is equivalent to considering safety formulas and assessing the first violation time step

                # train_traces
                train_res, train_p_stats = eval_all_parser(train_traces_tensor, start_paddings_train)
                assert np.all(train_res[train_p_stats >= 0] == 1), "Found train_p_stats >= 0 where train_res != 1"
                train_p_stat = round(np.mean(train_p_stats[train_gt == 1]),2)
                matched_values = train_p_stats[(train_res == train_gt) & (train_gt == 1)]
                train_p_stat_ok_recognized = round(np.mean(matched_values) if matched_values.size > 0 else -1, 2)
                tn_train, fp_train, fn_train, tp_train = confusion_matrix(
                    train_gt, train_res, labels=[0, 1]
                ).ravel()
                
                precision_train = tp_train/(tp_train+fp_train) if (tp_train+fp_train) > 0 else 1.
                far_train = fp_train/(tn_train + fp_train) if tn_train + fp_train > 0 else 0.
                recall_train = tp_train/(tp_train + fn_train)  if tp_train + fn_train > 0 else 1.
                f1_score_train = (2*precision_train*recall_train)/(precision_train+recall_train) if precision_train*recall_train > 0 else 0.
    
                # val_traces
                val_res, val_p_stats = eval_all_parser(val_traces_tensor, start_paddings_val)
                assert np.all(val_res[val_p_stats >= 0] == 1), "Found val_p_stats >= 0 where val_res != 1"
                val_p_stat = round(np.mean(val_p_stats[val_gt == 1]),2)
                matched_values = val_p_stats[(val_res == val_gt) & (val_gt == 1)]
                val_p_stat_ok_recognized = round(np.mean(matched_values) if matched_values.size > 0 else -1, 2)
                tn_val, fp_val, fn_val, tp_val = confusion_matrix(
                    val_gt, val_res, labels=[0, 1]
                ).ravel()
                
                precision_val = tp_val/(tp_val+fp_val) if (tp_val+fp_val) > 0 else 1.
                far_val = fp_val/(tn_val + fp_val) if tn_val + fp_val > 0 else 0.
                recall_val = tp_val/(tp_val + fn_val)  if tp_val + fn_val > 0 else 1.
                f1_score_val = (2*precision_val*recall_val)/(precision_val+recall_val) if precision_val*recall_val > 0 else 0.
    
    
                print("Running stats TRAIN:", 'precision', precision_train, 'far', far_train, 'recall', recall_train, 'f1_score', f1_score_train)
                print("Running stats VAL:", 'precision', precision_val, 'far', far_val, 'recall', recall_val, 'f1_score', f1_score_val)
    
                # add unit stats
                fw_stats_train.loc[len(fw_stats_train), :] = [epoch * len(batches) + i_batch, tp_train, fp_train, tn_train, fn_train, train_p_stat, train_p_stat_ok_recognized]    
                fw_stats_val.loc[len(fw_stats_val), :] = [epoch * len(batches) + i_batch, tp_val, fp_val, tn_val, fn_val, val_p_stat, val_p_stat_ok_recognized] 


            
            res = {'dts_pool':dts_pool.drop(columns='mon'), 'dropped_pool':dropped_pool.drop(columns='mon'),
                  'fw_stats_train':fw_stats_train, 'precision_train':precision_train, 'far_train':far_train,'recall_train':recall_train, 'f1_score_train':f1_score_train,
                  'fw_stats_val':fw_stats_val, 'precision_val':precision_val, 'far_val':far_val, 'recall_val':recall_val, 'f1_score':f1_score_val}    

            
    
            write_pickle(res, save_folder + 'framework_training_results_seed_' + str(seed_number_param) + '_dataset_' + dataset_name + output_pickle_file_suffix +'.pickle')

        
        # Framework training early stopping
        #if len(average_trace_length_history) > 1 and not(average_trace_length_history[-1] <= average_trace_length_history[-2]): 
        #    print("Stopping framework training due to non-sufficiently increasing preemptiveness:", average_trace_length_history[-2] - average_trace_length_history[-1])
        #    break
                
    print('Train time:', time.time() - start_train)        

 
    return res





####################################################################################################
# Test the framework
####################################################################################################

def test_process(args):

    dts_pool = args[0] 
    data = args[1] # training set traces
    val_traces = args[2] # test set traces

    scl = dts_pool.iloc[0]["scl"]
    if list(scl.feature_names_in_) != list(EXTRACT_STL.signal_columns):
        raise ValueError(
            "Pool scaler features do not match the current sensor columns.\n"
            f"Pool features: {list(scl.feature_names_in_)}\n"
            f"Current features: {list(EXTRACT_STL.signal_columns)}"
        )

    # Initialize framework performance values 
    precision_train = 0
    far_train = 0
    recall_train = 0
    f1_score_train = 0
    precision_val = 0
    far_val = 0
    recall_val = 0
    f1_score_val = 0
    train_p_stat_ok_recognized = -1
    train_p_stat = -1
    val_p_stat_ok_recognized = -1
    val_p_stat = -1
    tp_val = 0
    tn_val = 0
    fp_val = 0
    fn_val = 0

    
    start_preprocess = time.time()

    print("Sending original (normalized & not augmented) training and validation traces to the GPU...")
    max_length_train = data.groupby('serial_number').size().max()
    max_length_val = val_traces.groupby('serial_number').size().max()

    
    def process_data(data_in, max_length, device, scl, signal_columns):
        grouped = data_in.groupby('serial_number', sort=False).indices
        n_units = len(grouped)
        n_signals = len(signal_columns)

        traces_np = np.full((n_units, max_length, n_signals), np.nan, dtype=numpy_float_precision)
        start_paddings = np.empty(n_units, dtype=numpy_int_precision)
        gt = np.empty(n_units, dtype=numpy_int_precision)

        signal_df = data_in[signal_columns]
        failure_values = data_in['failure'].to_numpy(dtype=numpy_int_precision)

        for i, row_indices in enumerate(grouped.values()):
            # Keep feature names when calling the scaler to match sklearn checks.
            trace_df = signal_df.iloc[row_indices]
            trace = scale_and_clip_signal_df(trace_df, scl)
            t_len = trace.shape[0]
            traces_np[i, :t_len, :] = trace
            start_paddings[i] = t_len
            gt[i] = failure_values[row_indices[0]]

        traces_tensor = torch.from_numpy(traces_np).to(device=device, dtype=torch_float_precision) # original traces, normalized and padded
        start_paddings_tensor = torch.from_numpy(start_paddings).to(device=device, dtype=torch_int_precision)

        return traces_tensor, start_paddings_tensor, gt

    
    train_traces_tensor, start_paddings_train, train_gt = process_data(data, max_length_train, device, scl, EXTRACT_STL.signal_columns)
    val_traces_tensor, start_paddings_val, val_gt = process_data(val_traces, max_length_val, device, scl, EXTRACT_STL.signal_columns)
    # Note: these traces are normalized and clipped


    end_preprocess = time.time() - start_preprocess
    print("Data preprocessing performed in", end_preprocess, "seconds\n")
    ### END: preprocessing of the traces


    # Auxiliary functions to be used in a multiprocessing fashion
    with torch.no_grad():
        parser = Lark(EXTRACT_STL.stl_grammar, parser='lalr', transformer=EXTRACT_STL.STLTransformer())
    def eval_all_parser_test(traces_tensor, paddings):
        if len(dts_pool) > 0:
            # Creating Batman formula
            formula = "BATMAN("
            for j in dts_pool.dt_number.values:
                dt = dts_pool[dts_pool.dt_number==j].iloc[0]
                formula += dt.formula.replace('"', '') + ","
            formula = formula[:-1] + ")"
            # Parsing the formula and calculating robustnesses
            assert 'BATMAN' in formula
            parsed_formula_function = parser.parse(formula) # `formula` is a string
            robs = parsed_formula_function(traces_tensor) # n_formulas x n_traces x length_traces
            assert robs.shape[2] < 9999
            mask = torch.isposinf(robs)
            robs[mask] = 1.0
            mask = torch.isneginf(robs)
            robs[mask] = -1.0        
            # Create mask_max, which maskes out padded timestamps
            time_indices = torch.arange(robs.shape[2], device=robs.device, dtype=torch_int_precision)
            mask_max = time_indices.unsqueeze(0) >= paddings.unsqueeze(1)
            # Expand mask_max to match robs shape
            mask_max_expanded = mask_max.unsqueeze(0).expand(robs.shape[0], -1, -1)
            # Apply the mask to robs
            robs_masked = robs.masked_fill(mask_max_expanded, -torch.inf)
            # Replace NaNs with negative infinity
            mask = torch.isnan(robs_masked)
            robs_masked[mask] = -torch.inf
            # Calculating the final result
            res = (torch.amax(robs_masked, dim=(0,2)).cpu().numpy() >= 0).astype(numpy_int_precision)

            mask = (robs_masked >= 0).to(torch_int_precision)
            indices = torch.argmax(mask, dim=2) # for each trace and formula, return the first index in which formula triggers
            no_positive_value = ~torch.any(mask, dim=2)
            indices[no_positive_value] = 9999 # dummy index considered larger than any trace length (see assert above)
            min_indices, min_formula_idx = torch.min(indices, dim=0) # earliest triggering index for each trace, and by which formula
            min_indices[min_indices == 9999] = -1 # dummy earliest triggering for traces with no triggerings
            preemptiveness_amount = min_indices.clone()
            preemptiveness_amount[preemptiveness_amount != -1] = paddings[preemptiveness_amount != -1] - preemptiveness_amount[preemptiveness_amount != -1] -1
            
            trace_idx = torch.arange(indices.shape[1], device=indices.device)
            earliest_rob = robs_masked[min_formula_idx, trace_idx, min_indices].clone()
            earliest_rob[min_indices == -1] = -1

            # for each tarce: 
            # res is 0 or 1
            # min_indices is the preemptiveness amount (>0 ideally, 0 = no preemptiveness, -1 = no detection)
            # earlies rob reports the robustness of the first detection index (if no detection, then = -1)
            return res, preemptiveness_amount.cpu().numpy().astype(numpy_int_precision), earliest_rob.cpu().numpy().astype(numpy_float_precision)

        else:
            return (
                np.zeros(len(traces_tensor), dtype=numpy_int_precision),
                np.full(len(traces_tensor), -1, dtype=numpy_int_precision),
                np.full(len(traces_tensor), -1, dtype=numpy_float_precision),
            )


    start_eval = time.time()

    # train_traces
    train_res, train_p_stats, train_earliest_rob = eval_all_parser_test(train_traces_tensor, start_paddings_train)
    assert np.all(train_res[train_p_stats >= 0] == 1), "Found train_p_stats >= 0 where train_res != 1"
    assert np.all(train_res[train_earliest_rob >= 0] == 1), "Found train_earliest_rob >= 0 where train_res != 1"
    train_p_stat = round(np.mean(train_p_stats[train_gt == 1]),2)
    matched_values = train_p_stats[(train_res == train_gt) & (train_gt == 1)]
    train_p_stat_ok_recognized = round(np.mean(matched_values) if matched_values.size > 0 else -1, 2)
    tn_train, fp_train, fn_train, tp_train = confusion_matrix(
        train_gt, train_res, labels=[0, 1]
    ).ravel()

    precision_train = tp_train/(tp_train+fp_train) if (tp_train+fp_train) > 0 else 1.
    far_train = fp_train/(tn_train + fp_train) if tn_train + fp_train > 0 else 0.
    recall_train = tp_train/(tp_train + fn_train)  if tp_train + fn_train > 0 else 1.
    f1_score_train = (2*precision_train*recall_train)/(precision_train+recall_train) if precision_train*recall_train > 0 else 0.

    # val_traces
    val_res, val_p_stats, val_earliest_rob = eval_all_parser_test(val_traces_tensor, start_paddings_val)
    assert np.all(val_res[val_p_stats >= 0] == 1), "Found val_p_stats >= 0 where val_res != 1"
    assert np.all(val_res[val_earliest_rob >= 0] == 1), "Found val_earliest_rob >= 0 where val_res != 1"
    val_p_stat = round(np.mean(val_p_stats[val_gt == 1]),2)
    matched_values = val_p_stats[(val_res == val_gt) & (val_gt == 1)]
    val_p_stat_ok_recognized = round(np.mean(matched_values) if matched_values.size > 0 else -1, 2)
    tn_val, fp_val, fn_val, tp_val = confusion_matrix(
        val_gt, val_res, labels=[0, 1]
    ).ravel()

    precision_val = tp_val/(tp_val+fp_val) if (tp_val+fp_val) > 0 else 1.
    far_val = fp_val/(tn_val + fp_val) if tn_val + fp_val > 0 else 0.
    recall_val = tp_val/(tp_val + fn_val)  if tp_val + fn_val > 0 else 1.
    f1_score_val = (2*precision_val*recall_val)/(precision_val+recall_val) if precision_val*recall_val > 0 else 0.
    
    print("Stats TRAIN:", 'precision', precision_train, 'far', far_train, 'recall', recall_train, 'f1_score', f1_score_train)
    print("Stats VAL:", 'precision', precision_val, 'far', far_val, 'recall', recall_val, 'f1_score', f1_score_val)
                      
    print('Eval time:', time.time() - start_eval)        

    return {"train_res":train_res, "train_p_stats":train_p_stats, "train_earliest_rob":train_earliest_rob, "train_gt":train_gt,
            "val_res":val_res, "val_p_stats":val_p_stats, "val_earliest_rob":val_earliest_rob, "val_gt":val_gt}




####################################################################################################
# Main procedure
####################################################################################################


## DETERMINE FILE TO USE AND SAVE
def main(params_dict, pool_file=None):
    save_folder = './runs/'

    print(params_dict)

    ####### BEGIN: Reading params dict and doing some checks
    # General params
    dataset_name = params_dict["dataset_name"]
    output_file_suffix = params_dict["output_file_suffix"]
    which_seed = params_dict["which_seed"]
    num_epochs = params_dict["num_epochs"]
    batch_size = params_dict["batch_size"]
    # Formula extraction params
    extraction_num_individuals=params_dict["extraction_num_individuals"]
    extraction_max_iter=params_dict["extraction_max_iter"] 
    extraction_patience = params_dict["extraction_patience"]
    extraction_early_stopping_frac = params_dict["extraction_early_stopping_frac"]
    extraction_boostrap_samples = params_dict["extraction_boostrap_samples"]
    extraction_lambda_lcb = params_dict['extraction_lambda_lcb']
    extraction_max_far = params_dict["extraction_max_far"]  
    extraction_min_max_height = params_dict['extraction_min_max_height']
    extraction_min_accuracy = params_dict["extraction_min_accuracy"]
    extraction_mutpb=params_dict["extraction_mutpb"] 
    extraction_crosspb=params_dict["extraction_crosspb"]
    extraction_margin_frac_elements = params_dict["extraction_margin_frac_elements"]
    extraction_worst_fitness_aggregation_weight = params_dict["extraction_worst_fitness_aggregation_weight"]
    extraction_operators = params_dict["extraction_operators"]
    extraction_max_good_witnesses = params_dict["extraction_max_good_witnesses"]
    # Data augmentation params
    n_augs_failure = params_dict["n_augs_failure"] 
    n_augs_good = params_dict["n_augs_good"]
    noise_kind = params_dict["noise_kind"]
    noise_scale = params_dict["noise_scale"]
    # Checks
    def require_param(condition, message):
        if not condition:
            raise ValueError(f"Invalid parameter configuration: {message}")

    def is_integer_param(value):
        return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))

    require_param(is_integer_param(which_seed) and 1 <= which_seed <= 10, "which_seed must be an integer in [1, 10]")
    require_param(is_integer_param(num_epochs) and num_epochs >= 1, "num_epochs must be an integer >= 1")
    require_param(is_integer_param(batch_size) and batch_size >= 1, "batch_size must be an integer >= 1")
    require_param(
        is_integer_param(extraction_num_individuals) and extraction_num_individuals >= 1,
        "extraction_num_individuals must be an integer >= 1",
    )
    require_param(
        extraction_num_individuals >= batch_size,
        "extraction_num_individuals must be greater than or equal to batch_size",
    )
    require_param(
        is_integer_param(extraction_max_iter) and extraction_max_iter >= 1,
        "extraction_max_iter must be an integer >= 1",
    )
    require_param(
        is_integer_param(extraction_patience) and extraction_patience >= 1,
        "extraction_patience must be an integer >= 1",
    )
    require_param(0 <= extraction_early_stopping_frac <= 1, "extraction_early_stopping_frac must be in [0, 1]")
    require_param(
        is_integer_param(extraction_boostrap_samples) and extraction_boostrap_samples >= 1,
        "extraction_boostrap_samples must be an integer >= 1",
    )
    require_param(
        0.5 <= extraction_worst_fitness_aggregation_weight <= 1,
        "extraction_worst_fitness_aggregation_weight must be in [0.5, 1]",
    )
    require_param(extraction_lambda_lcb >= 0, "extraction_lambda_lcb must be >= 0")
    require_param(0 <= extraction_max_far < 1, "extraction_max_far must be in [0, 1)")

    try:
        height_bounds = [int(value) for value in extraction_min_max_height.split(",")]
    except (AttributeError, ValueError) as exc:
        raise ValueError(
            "Invalid parameter configuration: extraction_min_max_height must contain two comma-separated integers"
        ) from exc
    require_param(
        len(height_bounds) == 2,
        "extraction_min_max_height must contain exactly two comma-separated integers",
    )
    require_param(
        height_bounds[0] >= 1 and height_bounds[1] >= height_bounds[0],
        "extraction_min_max_height must satisfy 1 <= minimum <= maximum",
    )

    require_param(0 <= extraction_min_accuracy <= 1, "extraction_min_accuracy must be in [0, 1]")
    require_param(
        extraction_mutpb >= 0
        and extraction_crosspb >= 0
        and extraction_mutpb + extraction_crosspb <= 1,
        "extraction_mutpb and extraction_crosspb must be non-negative and sum to at most 1",
    )
    require_param(
        0 <= extraction_margin_frac_elements <= 0.5,
        "extraction_margin_frac_elements must be in [0, 0.5]",
    )
    require_param(
        is_integer_param(n_augs_failure) and n_augs_failure >= 0,
        "n_augs_failure must be an integer >= 0",
    )
    require_param(
        is_integer_param(n_augs_good) and n_augs_good >= 0,
        "n_augs_good must be an integer >= 0",
    )
    require_param(
        isinstance(noise_scale, (int, float, np.integer, np.floating))
        and not isinstance(noise_scale, (bool, np.bool_))
        and np.isfinite(noise_scale)
        and noise_scale >= 0,
        "noise_scale must be a finite number >= 0",
    )

    try:
        noise_probabilities = [float(value) for value in noise_kind.split(",")]
    except (AttributeError, ValueError) as exc:
        raise ValueError(
            "Invalid parameter configuration: noise_kind must contain comma-separated numbers"
        ) from exc
    require_param(
        len(noise_probabilities) == 3,
        "noise_kind must contain exactly three comma-separated probabilities",
    )
    require_param(
        all(0 <= probability <= 1 for probability in noise_probabilities),
        "every noise_kind probability must be in [0, 1]",
    )
    require_param(
        (n_augs_failure == 0 and n_augs_good == 0)
        or sum(noise_probabilities) > 0,
        "at least one noise_kind probability must be positive when augmentation is enabled",
    )

    allowed_operators = {'a', 'o', 'i', 'n', 'H', 'O', 'S', 'Y', 'I'}
    invalid_operators = [operator for operator in extraction_operators if operator not in allowed_operators]
    require_param(not invalid_operators, f"unsupported extraction operators: {invalid_operators}")
    require_param(
        is_integer_param(extraction_max_good_witnesses)
        and (extraction_max_good_witnesses == -1 or extraction_max_good_witnesses > 1),
        "extraction_max_good_witnesses must be the integer -1 or an integer greater than 1",
    )
    ####### END: Reading params dict and doing some checks
    

    cur_timestamp = str(datetime.datetime.now()).replace(" ", "_")
    params_dict["cur_timestamp"] = cur_timestamp

    os.makedirs(save_folder, exist_ok=True)

    with open(save_folder + dataset_name + "_" + output_file_suffix + "_" + cur_timestamp + "_params", 'w') as file:
        file.write(str(params_dict))

    output_pickle_file_suffix = "_" + output_file_suffix + "_" + cur_timestamp


    train_file = os.path.join(params_dict["dataset_path"], "framework_train.csv")
    test_file = os.path.join(params_dict["dataset_path"], "framework_test.csv")

    original_training_data = pd.read_csv(train_file, sep=",", header=0, encoding="UTF-8")
    original_test_data = pd.read_csv(test_file, sep=",", header=0, encoding="UTF-8")


    '''
    # TO RUN THE FRAMEWORK IN TRAINING+VALIDATION MODE, EXTRACTING THE VALIDATION SET FROM THE VALIDATION SET, PLEASE UNCOMMENT THIS CODE
    # THIS CAN BE DONE, FOR INSTANCE, TO PERFORM HYPERPARAMETER TUNING
    from sklearn.model_selection import train_test_split

    instances = original_training_data[["serial_number", "failure"]].drop_duplicates()
    split_column = "serial_number"

    if "mapss" in dataset_name.lower():
        # need to be careful with trace splitting on C-MAPSS
        instances = instances.copy()
        instances["split_group"] = (instances["serial_number"].astype(str).str.replace(r"_good$", "", regex=True))
        instances = (instances.groupby("split_group", as_index=False).agg(failure=("failure", "max")))
        split_column = "split_group"

    train_ids, test_ids = train_test_split(instances[split_column],test_size=0.10,random_state=42,stratify=instances["failure"],)

    if "mapss" in dataset_name.lower():
        # need to be careful with trace splitting on C-MAPSS
        row_groups = (original_training_data["serial_number"].astype(str).str.replace(r"_good$", "", regex=True))
    else:
        row_groups = original_training_data["serial_number"]

    original_test_data = original_training_data[row_groups.isin(test_ids)].copy()
    original_training_data = original_training_data[row_groups.isin(train_ids)].copy()
    '''
    

    # Setting correct data types: metadata and label
    validate_no_missing_values(original_training_data, "framework_train.csv")
    validate_no_missing_values(original_test_data, "framework_test.csv")

    original_training_data['serial_number']=original_training_data['serial_number'].astype(str)
    for col in ["date", "failure"]:
        if not np.all(np.equal(original_training_data[col], np.floor(original_training_data[col]))):
            raise ValueError(f"Training column '{col}' contains non-integer values.")
        original_training_data[col] = original_training_data[col].astype(numpy_int_precision)

    original_test_data['serial_number']=original_test_data['serial_number'].astype(str) 
    for col in ["date", "failure"]:
        if not np.all(np.equal(original_test_data[col], np.floor(original_test_data[col]))):
            raise ValueError(f"Test column '{col}' contains non-integer values.")
        original_test_data[col] = original_test_data[col].astype(numpy_int_precision)

    sensor_columns_train = validate_framework_dataframe(original_training_data, "framework_train.csv")
    sensor_columns_test = validate_framework_dataframe(original_test_data, "framework_test.csv")

    if sensor_columns_train != sensor_columns_test:
        raise ValueError("Different feature columns in training and test dataframes.")
    sensor_columns = sensor_columns_train

    # Setting correct data types: features
    original_training_data[sensor_columns]=original_training_data[sensor_columns].astype(numpy_float_precision)
    original_test_data[sensor_columns]=original_test_data[sensor_columns].astype(numpy_float_precision)  

    # Retrieving column types
    column_types={}
    for c in sensor_columns:
        column_types[c] = re.sub(r'[0-9]+', '', original_training_data[c].dtype.name)
    

    # Random seeds generated with: np.random.randint(low=0, high=4294967295, size=10, dtype='uint32')
    seeds =  [996008960, 2264651732, 3144278649, 3742359108, 39449277,
            521047483, 3679309865, 4181959796, 3975045990, 2806527179]
    seed =  seeds[which_seed-1:which_seed][0]

    
    processes=max(1, min((os.cpu_count() or 1) - 1, extraction_num_individuals, 72)) # how many individuals to evaluate at the same time
    print('Processes:', processes, "\n")
    
    gp_instance = EXTRACT_STL(data=original_training_data, signal_columns=sensor_columns, processes=processes, seed_in=42, 
                              min_max_height = extraction_min_max_height, extraction_lambda_lcb=extraction_lambda_lcb, 
                              extraction_patience=extraction_patience, extraction_margin_frac_elements=extraction_margin_frac_elements,
                              maxfar=extraction_max_far, extraction_max_iter=extraction_max_iter, 
                              extraction_num_individuals=extraction_num_individuals, extraction_mutpb=extraction_mutpb, 
                              extraction_crosspb=extraction_crosspb, minacc=extraction_min_accuracy, extraction_boostrap_samples=extraction_boostrap_samples, 
                              worst_fitness_aggregation_weight=extraction_worst_fitness_aggregation_weight, extraction_operators=extraction_operators, extraction_max_good_witnesses=extraction_max_good_witnesses)

    if pool_file is None:
        warn_about_extraction_operator_configuration()

        

    print("Dataset statistics (training):")
    print("  - Overall shape:", original_training_data.shape)
    print("  - Number of failure traces:", len(original_training_data[original_training_data.failure == 1]['serial_number'].unique()))
    print("  - Number of good traces:", len(original_training_data[original_training_data.failure == 0]['serial_number'].unique()))
    print("  - Average trace length:", round(original_training_data.groupby('serial_number').size().mean(), 2))

    print("Dataset statistics (test):")
    print("  - Overall shape:", original_test_data.shape)
    print("  - Number of failure traces:", len(original_test_data[original_test_data.failure == 1]['serial_number'].unique()))
    print("  - Number of good traces:", len(original_test_data[original_test_data.failure == 0]['serial_number'].unique()))
    print("  - Average trace length:", round(original_test_data.groupby('serial_number').size().mean(), 2))
    
    print("")     


    if pool_file is None:
        print("Framework running in TRAINING mode...")

        unique_serials_gw = original_training_data[original_training_data.failure == 0]['serial_number'].unique()
        if extraction_max_good_witnesses != -1 and extraction_max_good_witnesses < len(unique_serials_gw):
            sampling_rng = np.random.default_rng(seed)
            print("Subsampling non-augmented good witnesses from", len(unique_serials_gw), "to", extraction_max_good_witnesses, "...")
            subsample_serials = sampling_rng.choice(unique_serials_gw, size=extraction_max_good_witnesses, replace=False)
            original_training_data = original_training_data[(original_training_data.failure == 1) | (original_training_data.serial_number.isin(subsample_serials))].copy()
            print("  > Kept", len(original_training_data[original_training_data.failure == 0]['serial_number'].unique()), "total non-augmented good witnesses.")   

        print("")

        framework_res = train_process((seed, original_training_data, extraction_boostrap_samples, num_epochs, 
                                        save_folder, dataset_name, output_pickle_file_suffix, n_augs_failure, sensor_columns, gp_instance, extraction_max_iter,
                                        extraction_num_individuals, extraction_mutpb, extraction_max_far, extraction_min_accuracy, column_types, original_test_data,
                                        noise_scale, noise_kind, n_augs_good, batch_size, extraction_crosspb,
                                        extraction_margin_frac_elements, which_seed, extraction_early_stopping_frac, extraction_worst_fitness_aggregation_weight, 
                                        extraction_operators, extraction_max_good_witnesses))

        return framework_res
    else:
        print("Framework running in TEST mode...")

        file = open(pool_file, 'rb')
        dts_pool = pickle.load(file)[0][0]
        file.close()


        if len(dts_pool) == 0:
            warnings.warn(
                "The loaded pool is empty; all traces will be classified as negative.",
                RuntimeWarning,
            )

            train_gt = (
                original_training_data.groupby("serial_number", sort=False)["failure"]
                .first()
                .to_numpy(dtype=numpy_int_precision)
            )
            val_gt = (
                original_test_data.groupby("serial_number", sort=False)["failure"]
                .first()
                .to_numpy(dtype=numpy_int_precision)
            )

            empty_res = {
                            "train_res": np.zeros_like(train_gt),
                            "train_p_stats": np.full_like(train_gt, -1),
                            "train_earliest_rob": np.full(train_gt.shape, -1, dtype=numpy_float_precision),
                            "train_gt": train_gt,
                            "val_res": np.zeros_like(val_gt),
                            "val_p_stats": np.full_like(val_gt, -1),
                            "val_earliest_rob": np.full(val_gt.shape, -1, dtype=numpy_float_precision),
                            "val_gt": val_gt,
                        }
            write_pickle(empty_res, save_folder + 'framework_test_results_seed_' + str(which_seed) + '_dataset_' + dataset_name + output_pickle_file_suffix +'.pickle')
            return empty_res

        else:
            
            test_results = test_process((dts_pool, original_training_data, original_test_data)) 
            write_pickle(test_results, save_folder + 'framework_test_results_seed_' + str(which_seed) + '_dataset_' + dataset_name + output_pickle_file_suffix +'.pickle')
            # {"train_res":train_res, "train_p_stats":train_p_stats, "train_earliest_rob":train_earliest_rob, "train_gt":train_gt,
            #    "val_res":val_res, "val_p_stats":val_p_stats, "val_earliest_rob":val_earliest_rob, "val_gt":val_gt}
            # _res and _gt are 0 (trace not belonging to the class) or 1 (trace belonging to the class)
            # _p_stats are -1 (no detection), 0 (detection with no preemptiveness), >0 (detection with preemptiveness)
            # _earliest_rob are -1 (no detection), >=0 (robustness at the max preemptiveness point)
            return test_results

    



if __name__ == "__main__":
    args = parse_cli_args()
    params_dict = load_params_dict(args.params_file)
    params_dict["dataset_name"] = os.path.basename(args.dataset_path)
    params_dict["dataset_path"] = args.dataset_path

    gpu_index, device = resolve_device(args.device)
    print("Available device:", device)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return_value = main(params_dict, pool_file=args.pool)
