#!/bin/bash

data_directory='./data/processed-emulator-inputs/'
figure_directory='./figures/'
log_directory='./logs/'
output_directory='./outputs/'

datasets=("sir" "couzin" "kauffman")
methods=("map" "vi" "mcmc")

# Valid options are "process", "time+process", "space+time+process"
model_types=("process" "time+process" "space+time+process")

specific_configs=("couzin_space+time+process_mcmc")

use_specific_configs=true

# Loop over varieties of surrogate (process, temporal/process, spatial/temporal/process)
# for model fitting
if [ "$use_specific_configs" = false ] ; then
    for dataset in "${datasets[@]}"
    do
        for model_type in "${model_types[@]}"
        do
            for fit_method in "${methods[@]}"
            do
                log_path=${log_directory}${dataset}_${model_type}_${fit_method}.log
                out_path=${output_directory}${dataset}_${model_type}_${fit_method}.json
                rm -f $log_path
                python src/cli.py fit_model ${data_directory}${dataset}.json $out_path  $model_type $fit_method
            done
        done
    done
fi

# Loop over specific configurations
if [ "$use_specific_configs" = true ] ; then
    for cfg in "${specific_configs[@]}"
    do
        IFS='_' read -ra cfg_parts <<< "$cfg"
        dataset=${cfg_parts[0]}
        model_type=${cfg_parts[1]}
        fit_method=${cfg_parts[2]}
        
        log_path=${log_directory}${cfg}.log
        out_path=${output_directory}${cfg}.json
        rm -f $log_path
        python src/cli.py fit_model ${data_directory}${dataset}.json $out_path $model_type $fit_method
    done
fi
