import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import eliot
import mlflow
import numpy as np
import scipy.stats as stats
import torch
import typer
from dotenv import load_dotenv
from typing_extensions import Annotated

from misophonia_dataset._log import setup_print_logging
from misophonia_dataset.interface import get_data_dir
from misophonia_dataset.main import get_dataset_from_name
from misophonia_dataset.misophonia_dataset import GeneratedMisophoniaDataset, PremadeMisophoniaDataset

from . import benchmarks
from ._utils import (
    SAMPLE_RATE,
    CustomMlFlowLogger,
    MisophoniaANCConfig,
    get_allocated_cpus,
    get_git_sha,
    log_dataset_config_diffs,
    make_dataloader,
    make_train_data_loader_factory,
    model_size,
    perform_eval,
    plot_average_spectogram_background,
    plot_average_spectrogram_by_trigger_category,
    prepare_dir_or_file,
    preprocess_to_webdataset_pt,
    print_mem,
    to_stereo_batch,
    to_stereo_output,
)
from .model import MisophoniaANCNet
from .train import get_loss_fn_from_name, train_model

setup_print_logging()
load_dotenv()
app = typer.Typer(help="Misophonia ANC model training and evaluation CLI.")

# torch.backends.cudnn.enabled = False # To resolve memory issue


@app.command()
def preprocess(
    name: Annotated[str, typer.Argument(..., help="Name of model directory.")],
    *,
    splits: Annotated[
        list[str],  # list[SplitT] but that causes typer error
        typer.Option(
            ...,
            "--split",
            help="Dataset split to generate (e.g., 'train', 'val', 'test')",
        ),
    ] = ["train", "val", "test"],
    overwrite: Annotated[bool, typer.Option(..., help="Whether to overwrite existing preprocessed shards.")] = False,
    data_base_dir: Annotated[Path | None, typer.Option(..., help="Base directory to load preprocessed audio.")] = None,
    num_workers: Annotated[
        int, typer.Option(..., help="Number of workers for data loading.", default_factory=lambda: get_allocated_cpus())
    ],
    samples_per_shard: Annotated[int, typer.Option(..., help="Number of samples per .tar shard.")] = 64,
    no_progress: Annotated[bool, typer.Option(..., help="Whether to disable progress bars.")] = False,
) -> None:
    """
    Pre-process data so it is as expected for the Misophonia ANC model.

    Will create a WebDataset with .tar shards containing the preprocessed data.
    It will contain torch files that are efficient to load during training and evaluation.
    """
    model_dir = get_data_dir(dataset_name=name, base_dir=data_base_dir)

    config = MisophoniaANCConfig.from_yaml(model_dir / "config.yaml", defaults={"mlflow_experiment": name})

    for split in splits:
        split_config = config.dataset_splits[split]
        shards_dir = model_dir / "webdataset" / split

        if shards_dir.exists():
            if overwrite:
                eliot.log_message(f"Deleting existing shards in {shards_dir}...", level="warning")
                for file in shards_dir.glob("*"):
                    file.unlink()
                eliot.log_message(f"Deleted existing shards in {shards_dir}.", level="info")
            else:
                eliot.log_message(
                    f"Preprocessed dataset already exists for split {split} at {shards_dir}.", level="warning"
                )
                eliot.log_message("Use --overwrite to overwrite existing preprocessed dataset.", level="warning")
                return

        metadata = {
            "git_sha": get_git_sha(),
            "timestamp": datetime.now().isoformat(),
            "split": split,
            "name": name,
            "samples_per_shard": samples_per_shard,
            "config": config.model_dump(mode="json", round_trip=True),
        }

        if split_config.from_premade:
            assert split_config.generated_config is None, (
                "generated_config should not be provided if from_premade is given"
            )
            dataset = PremadeMisophoniaDataset(name=split_config.from_premade, base_save_dir=data_base_dir)
            dataset_split = dataset.get_split(split)
        else:
            assert split_config.generated_source_data is not None, (
                "source_data must be provided if from_premade is not given"
            )
            assert split_config.generated_config is not None, (
                "generated_config must be provided if from_premade is not given"
            )

            eliot.log_message("Generating using:", level="debug")
            eliot.log_message(f"{split_config.generated_source_data=}", level="debug")
            eliot.log_message(f"{split_config.generated_config=}", level="debug")
            eliot.log_message(
                f"Using {num_workers} workers for data loading during generation (total CPU count = {os.cpu_count()}, allocated = {get_allocated_cpus()}).",
                level="debug",
            )
            source_data = tuple(
                get_dataset_from_name(name, base_dir=data_base_dir) for name in split_config.generated_source_data
            )
            dataset = GeneratedMisophoniaDataset(source_data=source_data)
            dataset_split = dataset.get_split(split, **split_config.generated_config)
            eliot.log_message(f"Generated {len(dataset_split)} samples for split {split}.", level="info")

        dataset_glob = preprocess_to_webdataset_pt(
            shards_dir,
            dataset_split,
            num_workers=num_workers,
            show_progress=not no_progress,
            samples_per_shard=samples_per_shard,
            metadata=metadata,
        )
        time.sleep(1)  # Ensure files are closed and logging is back to normal before logging completion message
        eliot.log_message(f"Saved preprocessed data to: {dataset_glob}", level="info")

    eliot.log_message(f"Completed preprocessing for splits: {splits}", level="info")


@app.command()
def train(
    name: Annotated[str, typer.Argument(..., help="Name of model directory.")],
    *,
    checkpoint: Annotated[
        str | None,
        typer.Option(
            ...,
            help="Name of model checkpoint file to load (e.g. 'weights_epoch_1.pt'). If 'init' or none given, a random untrained model will be used.",
        ),
    ] = None,
    num_workers: Annotated[
        int,
        typer.Option(
            ...,
            help="Number of workers for data loading. A few will suffice, too many will consume extensive memory.",
            default_factory=lambda: 8,
        ),
    ],
    data_base_dir: Annotated[Path | None, typer.Option(..., help="Base directory to load preprocessed audio.")] = None,
    fast_data_dir: Annotated[
        Path | None,
        typer.Option(
            ...,
            help="Move the preprocessed data to this directory before training. Useful on HPCs. WARNING: Data in this dir will be deleted.",
            envvar="FAST_DATA_DIR",
        ),
    ] = None,
    resume_mlflow: Annotated[
        bool,
        typer.Option(
            ...,
            help="Whether to resume MLflow run from checkpoint if MLflow tracking is enabled and checkpoint contains MLflow run ID. If false, will always start a new MLflow run.",
        ),
    ] = True,
    reset_epoch: Annotated[
        bool,
        typer.Option(
            ...,
            help="Whether to restart training from epoch 0. If false, will continue from the epoch specified in the checkpoint metadata (if checkpoint is provided).",
        ),
    ] = False,
    skip_subtraction: Annotated[
        bool,
        typer.Option(
            ...,
            help="Whether to skip subtraction of input mix from model output when calculating metrics.",
        ),
    ] = True,
    val_batch_size: Annotated[
        int | None,
        typer.Option(..., help="Batch size for validation dataloader. Defaults to same as training batch size."),
    ] = None,
    mlflow_uri: Annotated[
        str | None, typer.Option(..., help="MLflow tracking URI.", envvar="MLFLOW_TRACKING_URI")
    ] = None,
    mlflow_username: Annotated[
        str | None, typer.Option(..., help="MLflow tracking username.", envvar="MLFLOW_TRACKING_USERNAME")
    ] = None,
    mlflow_password: Annotated[
        str | None, typer.Option(..., help="MLflow tracking password.", envvar="MLFLOW_TRACKING_PASSWORD")
    ] = None,
) -> None:
    """
    Train the Misophonia ANC model.
    """  # TODO: Improve docs
    print_mem("start")
    model_dir = get_data_dir(dataset_name=name, base_dir=data_base_dir)

    config = MisophoniaANCConfig.from_yaml(model_dir / "config.yaml", defaults={"mlflow_experiment": name})

    dataset_dir = model_dir / "webdataset"
    if fast_data_dir is not None:
        dataset_dir_orig = dataset_dir
        dataset_dir = Path(fast_data_dir) / name / "webdataset"
        dataset_dir.mkdir(parents=True, exist_ok=True)
        eliot.log_message(
            f"Copying preprocessed data from {dataset_dir_orig} to {dataset_dir} using rsync... May take a while for nodes that have not yet loaded the data into the fast data dir.",
            level="info",
        )
        subprocess.run(["rsync", "-a", "--delete", str(dataset_dir_orig) + "/", str(dataset_dir) + "/"], check=True)
        eliot.log_message(f"Copied preprocessed data to {dataset_dir}.", level="debug")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eliot.log_message(f"Using device: {device}", level="debug")
    checkpoint = None if (checkpoint == "init" or checkpoint is None) else model_dir / "checkpoints" / checkpoint
    if checkpoint is None:
        eliot.log_message("No checkpoint provided. Initializing random model.", level="info")
    else:
        eliot.log_message(f"Loading model from checkpoint: {checkpoint}", level="info")
    model, checkpoint_metadata = MisophoniaANCNet.from_config(config, checkpoint=checkpoint, device=device)

    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"
    shards_train = train_dir.glob("data-*.tar")
    shards_val = val_dir.glob("data-*.tar")
    log_dataset_config_diffs(config, val_dir / "metadata.json", "val")
    log_dataset_config_diffs(config, train_dir / "metadata.json", "train")

    total_samples = None
    if config.limit_train_samples is not None:
        assert (
            "train" in config.dataset_splits
            and config.dataset_splits["train"].generated_config is not None
            and config.dataset_splits["train"].generated_config.get("num_samples") is not None
        ), "num_samples must be provided in the dataset config for the train split if limit_train_samples is given."
        total_samples = config.dataset_splits["train"].generated_config["num_samples"]

    train_loader_factory = make_train_data_loader_factory(
        shards_train,
        samples_per_epoch=config.limit_train_samples,
        total_samples=total_samples,
        # Arguments to make_dataloader:
        batch_size=config.batch_size,
        num_workers=num_workers,
        include_clean_mix=model.ground_truth_target == "clean_mix",
        include_isolated_trigger=model.ground_truth_target == "isolated_trigger",
        max_length=(
            config.dataset_splits["train"].generated_config.get("max_length")
            if "train" in config.dataset_splits and config.dataset_splits["train"].generated_config is not None
            else None
        ),
        stereo_to_mono=config.stereo_to_mono,
    )
    val_loader = make_dataloader(
        shards_val,
        batch_size=val_batch_size if val_batch_size is not None else config.batch_size,
        num_workers=num_workers,
        include_clean_mix=model.ground_truth_target == "clean_mix"
        or (not skip_subtraction and config.subtraction_methods is not None and len(config.subtraction_methods) > 0),
        include_isolated_trigger=model.ground_truth_target == "isolated_trigger",
        max_length=(
            config.dataset_splits["val"].generated_config.get("max_length")
            if "val" in config.dataset_splits and config.dataset_splits["val"].generated_config is not None
            else None
        ),
        stereo_to_mono=config.stereo_to_mono,
        drop_last=False,
    )

    if mlflow_uri is not None and config.mlflow_experiment is not None:
        if mlflow_username is None or mlflow_password is None:
            raise ValueError("MLflow username and password must be provided if MLflow URI is provided.")
        else:
            os.environ["MLFLOW_TRACKING_USERNAME"] = mlflow_username
            os.environ["MLFLOW_TRACKING_PASSWORD"] = mlflow_password
            mlflow.set_tracking_uri(mlflow_uri)
            mlflow.set_experiment(config.mlflow_experiment)

            mlflow_existing_id = checkpoint_metadata.get("mlflow_run_id", None) if resume_mlflow else None
            mlflow.start_run(
                run_id=mlflow_existing_id,  # If resuming from checkpoint, continue the same MLflow run
                run_name=f"Train {name} at {datetime.now().isoformat()}",  # Name if starting new run
            )

            mlflow_artifact = f"parameters_{datetime.now().isoformat()}.json"
            mlflow_parameters = {
                "timestamp": datetime.now().isoformat(),
                "checkpoint_metadata": checkpoint_metadata,
                "git_sha": get_git_sha(),
                "command": sys.argv,
                "hostname": os.uname().nodename,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "config": config.model_dump(mode="json", round_trip=True),
            }
            mlflow.log_dict(mlflow_parameters, mlflow_artifact)

            if mlflow_existing_id is None:
                mlflow.log_params(mlflow_parameters["config"])
            else:
                mlflow.set_tag("resumed", True)  # noqa: FBT003
                eliot.log_message(
                    f"Not updating MLflow parameters. Check {mlflow_artifact} artifact for checkpointed parameters.",
                    level="debug",
                )

            run_link = f"{mlflow.get_tracking_uri()}/#/experiments/{mlflow.get_experiment_by_name(config.mlflow_experiment).experiment_id}/runs/{mlflow.get_run(mlflow.active_run().info.run_id).info.run_id}"
            run_name = mlflow.get_run(mlflow.active_run().info.run_id).data.tags.get(
                "mlflow.runName", "Unknown Run Name"
            )
            eliot.log_message(f"Tracking using MLflow '{run_name}': {run_link}", level="info")

    try:
        train_model(
            model,
            device=device,
            train_loader_factory=train_loader_factory,
            val_loader=val_loader,
            n_epochs=config.num_epochs,
            checkpoint_epoch=checkpoint_metadata.get("epoch", 0) if not reset_epoch else 0,
            loss_option=config.loss_option,
            save_dir=Path(model_dir),
            global_step_train_start=checkpoint_metadata.get("global_step_train", 0),
            global_step_val_start=checkpoint_metadata.get("global_step_val", 0),
            skip_subtraction=skip_subtraction,
            eval_mono_to_stereo=config.stereo_to_mono,
            ema=checkpoint_metadata.get("ema_model", None),
            train_only_layers=config.train_only_layers,
            **config.model_hyperparams,
        )
        cp_best_epoch(name, data_base_dir=data_base_dir)
    finally:
        if mlflow_uri is not None:
            mlflow.end_run()


@app.command()
def cp_best_epoch(
    names: Annotated[list[str], typer.Argument(..., help="Name of model directory.")],
    *,
    data_base_dir: Annotated[Path | None, typer.Option(..., help="Base directory to load preprocessed audio.")] = None,
    metric: Annotated[
        str, typer.Option(..., help="Metric name to determine best checkpoint.")
    ] = "val_si_snr_improvement",
) -> None:
    """Copy the best checkpoint based on the specified metric to a file named 'best_weights.pt' in the checkpoints directory."""
    if isinstance(names, str):
        names = [names]
    for name in names:
        eliot.log_message(f"Finding best checkpoint for model {name} based on metric {metric}...", level="info")
        model_dir = get_data_dir(dataset_name=name, base_dir=data_base_dir)
        checkpoints_dir = model_dir / "checkpoints"

        if not checkpoints_dir.exists():
            eliot.log_message(
                f"Checkpoints directory {checkpoints_dir} does not exist for {name}. Skipping.", level="error"
            )
            continue

        best_metric = None
        best_checkpoint = None
        for checkpoint_file in checkpoints_dir.glob("*.pt"):
            if checkpoint_file.name == "best_weights.pt":
                old_best_file = checkpoint_file.with_name(f"best_weights.old-{datetime.now().isoformat()}.pt")
                try:
                    shutil.move(checkpoint_file, old_best_file)
                except Exception as e:
                    eliot.log_message(
                        f"Failed to rename existing best checkpoint {checkpoint_file} to {old_best_file}: {e}",
                        level="error",
                    )
                    continue
                eliot.log_message(
                    f"Renamed existing best checkpoint {checkpoint_file} to {old_best_file}",
                    level="warning",
                )
                continue  # Skip previously copied best checkpoint to avoid confusion

            checkpoint_data = torch.load(checkpoint_file, map_location="cpu")
            checkpoint_metric = checkpoint_data.get(metric, None)
            if checkpoint_metric is None:
                eliot.log_message(
                    f"Checkpoint {checkpoint_file} does not contain metric {metric}. Skipping this checkpoint for best checkpoint selection.",
                    level="warning",
                )
                continue
            if best_metric is None or checkpoint_metric > best_metric:
                best_metric = checkpoint_metric
                best_checkpoint = checkpoint_file

        if best_checkpoint is not None:
            best_checkpoint_path = checkpoints_dir / "best_weights.pt"
            try:
                shutil.copy(best_checkpoint, best_checkpoint_path)
            except Exception as e:
                eliot.log_message(
                    f"Failed to copy best checkpoint {best_checkpoint} to {best_checkpoint_path}: {e}",
                    level="error",
                )
                continue
            eliot.log_message(f"Copied best checkpoint {best_checkpoint} to {best_checkpoint_path}", level="info")
        else:
            eliot.log_message(f"No checkpoint found with metric {metric} for model {name}", level="warning")


@app.command()
def evaluate(
    names: Annotated[list[str], typer.Argument(..., help="Name of model directory.")],
    *,
    splits: Annotated[
        list[str],  # list[SplitT] but that causes typer error
        typer.Option(
            ...,
            "--split",
            help="Dataset split to generate (e.g., 'train', 'val', 'test')",
        ),
    ] = ["train", "val", "test"],
    collect_to: Annotated[
        str | None,
        typer.Option(
            ...,
            help="Extra name of dir the copy results files to (will also copy to the model dir).",
        ),
    ] = None,
    checkpoint: Annotated[
        str,
        typer.Option(..., help="Name of model checkpoint to load. If 'init', a random untrained model will be used."),
    ] = "best_weights.pt",
    overwrite: Annotated[bool, typer.Option(..., help="Whether to overwrite existing samples.")] = False,
    limit_samples: Annotated[
        int | None,
        typer.Option(..., help="Number of samples to examine model output"),
    ] = None,
    save_samples: Annotated[int, typer.Option(..., help="Number of examples to save to disk.")] = 50,
    batch_size: Annotated[
        int | None,
        typer.Option(..., help="Batch size for evaluation. Defaults to the value specified in the model config."),
    ] = None,
    num_workers: Annotated[
        int,
        typer.Option(
            ...,
            help="Number of workers for data loading. A few will suffice, too many will consume extensive memory.",
        ),
    ] = 2,
    data_base_dir: Annotated[Path | None, typer.Option(..., help="Base directory to load preprocessed audio.")] = None,
    warm_up: Annotated[
        int, typer.Option(..., help="Number of iterations to run for warming up the model before measuring latency.")
    ] = 10,
    ema: Annotated[
        bool, typer.Option(..., help="Whether to evaluate the EMA version of the model if it exists in the checkpoint.")
    ] = False,
    randomize_labels: Annotated[
        bool, typer.Option(..., help="Whether to randomize the labels during evaluation.")
    ] = False,
) -> None:
    """
    Function to compare sample gts and mixes to model outputs.
    """
    errors = []
    collect_to = (
        get_data_dir(dataset_name=collect_to, base_dir=data_base_dir) / "collected_eval_results"
        if collect_to is not None
        else None
    )
    for name in names:
        model_dir = get_data_dir(dataset_name=name, base_dir=data_base_dir)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        for split in splits:
            try:
                eliot.log_message(
                    f"Evaluating model {name} on split {split} using checkpoint {checkpoint} with limit_samples={limit_samples} and save_samples={save_samples}...",
                    level="info",
                )
                checkpoint_name = f"{'ema_' if ema else ''}{checkpoint.replace('.pt', '')}"

                filename_prefix = (
                    f"{checkpoint_name}_{split}{f'_{limit_samples}samples' if limit_samples is not None else ''}"
                )
                if randomize_labels:
                    filename_prefix += "_random_labels"
                results_file = model_dir / "eval_results" / f"{filename_prefix}_results.json"
                aggregated_results_file = model_dir / "eval_results" / f"{filename_prefix}_aggregated_results.json"
                prepare_dir_or_file(results_file, overwrite=overwrite, is_dir=False)
                prepare_dir_or_file(aggregated_results_file, overwrite=True, is_dir=False)

                if save_samples == 0:
                    samples_dir = None
                else:
                    if not randomize_labels:
                        samples_dir = model_dir / "samples" / checkpoint_name / split
                    else:
                        samples_dir = model_dir / "samples" / f"{checkpoint_name}_random_labels" / split
                    prepare_dir_or_file(samples_dir, overwrite=overwrite, is_dir=True)

                checkpoint_file = model_dir / "checkpoints" / checkpoint
                if checkpoint == "init":
                    checkpoint_file = None
                    eliot.log_message("Using random untrained model for inference.", level="info")

                config = MisophoniaANCConfig.from_yaml(model_dir / "config.yaml", defaults={"mlflow_experiment": name})
                model, model_metadata = MisophoniaANCNet.from_config(config, checkpoint=checkpoint_file, device=device)
                if ema:
                    ema_wrapper = model_metadata.get("ema_model")
                    if ema_wrapper is None:
                        raise ValueError(
                            f"EMA model not found in checkpoint {checkpoint_file} "
                            f"for model {name}. Cannot evaluate EMA version."
                        )
                    model.load_state_dict(model_metadata["ema_model"].model.state_dict())

                model.eval()

                dataset_split_dir = model_dir / "webdataset" / split
                eliot.log_message(f"Loading {split} data from {dataset_split_dir}", level="debug")
                shards_split = tuple(dataset_split_dir.glob("data-*.tar"))
                if len(shards_split) == 0:
                    eliot.log_message(
                        f"No data shards found for split {split} at {dataset_split_dir}. Skipping evaluation for this split.",
                        level="error",
                    )
                    continue
                log_dataset_config_diffs(config, dataset_split_dir / "metadata.json", split)
                split_loader = make_dataloader(
                    shards_split,
                    batch_size=batch_size if batch_size is not None else config.batch_size,
                    num_workers=num_workers,
                    include_metadata=True,
                    include_clean_mix=model.ground_truth_target == "clean_mix"
                    or (config.subtraction_methods is not None and len(config.subtraction_methods) > 0),
                    include_isolated_trigger=model.ground_truth_target == "isolated_trigger",
                    max_length=(
                        config.dataset_splits[split].generated_config.get("max_length")
                        if split in config.dataset_splits and config.dataset_splits[split].generated_config is not None
                        else None
                    ),
                    stereo_to_mono=config.stereo_to_mono,
                    limit=limit_samples,
                    drop_last=False,
                    randomize_labels=randomize_labels,
                )

                res, agg_res = perform_eval(
                    model,
                    split_loader,
                    save_results_to=results_file,
                    save_aggregated_results_to=aggregated_results_file,
                    aggregated_results_kwargs={
                        "group_by": (
                            ("fg_categories", "is_trigger"),
                            "__len__(fg_categories)",
                            "__len__(bg_categories)",
                            ("__len__(fg_categories)", "__len__(bg_categories)"),
                            "is_trigger",
                        )
                    },
                    calculate_metrics_kwargs={
                        "calculate_ild_itd": True,
                    },
                    mono_to_stereo=config.stereo_to_mono,
                    save_num_samples=save_samples,
                    save_samples_to=samples_dir,
                    device=device,
                    warm_up_iters=warm_up,
                    loss_fn=get_loss_fn_from_name(config.loss_option),
                    mlflow_logger=CustomMlFlowLogger(),  # Inactive
                )

                eliot.log_message(
                    f"Aggregated results of 'x':\n{json.dumps(agg_res.get('x'), indent=4)}", level="debug"
                )

                eliot.log_message(f"{name}: Evaluated {len(res)} {split} samples", level="info")

                if collect_to is not None:
                    extra_results_file = collect_to / f"{name}_{results_file.name}"
                    extra_aggregated_results_file = collect_to / f"{name}_{aggregated_results_file.name}"
                    prepare_dir_or_file(extra_results_file, overwrite=overwrite, is_dir=False)
                    prepare_dir_or_file(extra_aggregated_results_file, overwrite=True, is_dir=False)
                    shutil.copy(results_file, extra_results_file)
                    shutil.copy(aggregated_results_file, extra_aggregated_results_file)
                    eliot.log_message(
                        f"Copied results to {collect_to} at {extra_results_file} and {extra_aggregated_results_file}",
                        level="info",
                    )

            except Exception as e:
                errors.append({"model_name": name, "split": split, "checkpoint": checkpoint, "error_message": str(e)})
                eliot.log_message(
                    f"Error during evaluation of model {name} on split {split} with checkpoint {checkpoint}: {e}",
                    level="error",
                )
                continue

    if len(errors) > 0:
        eliot.log_message(
            f"Completed evaluation with {len(errors)} errors. Error details:\n{json.dumps(errors, indent=4)}",
            level="error",
        )
    else:
        eliot.log_message("Completed evaluation with no errors.", level="info")


@app.command()
def visualize_data(
    name: Annotated[str, typer.Argument(..., help="Name of model directory.")],
    *,
    split: Annotated[
        str,
        typer.Option(..., help="Dataset split to visualize (e.g., 'train', 'val', 'test')"),
    ] = "train",
    num_workers: Annotated[
        int,
        typer.Option(
            ...,
            help="Number of workers for data loading. A few will suffice, too many will consume extensive memory.",
        ),
    ] = 2,
    save_background: Annotated[
        bool, typer.Option(..., help="Whether to save background spectrograms (i.e., non-trigger samples) separately.")
    ] = False,
    find_average: Annotated[
        bool,
        typer.Option(
            ...,
            help="Whether to find average spectrograms across all examples of each category, instead of just one example.",
        ),
    ] = False,
    data_base_dir: Annotated[Path | None, typer.Option(..., help="Base directory to load preprocessed audio.")] = None,
) -> None:
    model_dir = get_data_dir(dataset_name=name, base_dir=data_base_dir)
    config = MisophoniaANCConfig.from_yaml(model_dir / "config.yaml", defaults={"mlflow_experiment": name})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_split_dir = model_dir / "webdataset" / split
    eliot.log_message(f"Loading {split} data from {dataset_split_dir}", level="debug")
    shards_split = tuple(dataset_split_dir.glob("data-*.tar"))

    max_length = (
        config.dataset_splits[split].generated_config.get("max_length")
        if split in config.dataset_splits and config.dataset_splits[split].generated_config is not None
        else None
    )
    split_loader = make_dataloader(
        shards_split,
        batch_size=config.batch_size,
        num_workers=num_workers,
        include_metadata=True,
        include_clean_mix=True,
        include_isolated_trigger=True,
        max_length=max_length,
    )

    if max_length is None:
        max_length = 7 * 44100
    eliot.log_message(f"Calculating average spectrograms of trigger categories of split {split}", level="info")
    plot_average_spectrogram_by_trigger_category(
        model_dir=model_dir,
        split=split,
        loader=split_loader,
        device=device,
        find_average=find_average,
        max_length=max_length,
    )
    eliot.log_message(
        f"Saved average spectrograms of trigger categories to {model_dir}/spectrograms/{split}", level="info"
    )

    if save_background:
        eliot.log_message(f"Calculating average spectorgram of background sounds of split {split}", level="info")
        plot_average_spectogram_background(model_dir, split, loader=split_loader, device=device, max_length=max_length)
        eliot.log_message(f"Saved average spectogram of background sounds to {model_dir}/spectrograms/{split}")


@app.command()
def sample_level_model_comparison(
    model_1: Annotated[
        str,
        typer.Argument(..., help="Name of first model directory."),
    ],
    model_2: Annotated[
        str,
        typer.Argument(..., help="Name of second model directory."),
    ],
    model_1_results_file: Annotated[
        str,
        typer.Option(
            ...,
            help="Name of end-to-end results file (e.g., 'best_weights.pt_test_results.json').",
        ),
    ],
    model_2_results_file: Annotated[
        str,
        typer.Option(
            ...,
            help="Name of extract-then-subtract results file (e.g., 'best_weights.pt_test_results.json').",
        ),
    ],
) -> None:
    """
    Compare end-to-end and extract-then-subtract models using a paired
    t-test on sample-level SI-SNR improvement scores.

    Samples are paired by idx. The end-to-end result uses pred_name='x',
    while the extract-then-subtract result uses pred_name='x_simple'.

    H0: mean paired SI-SNRi difference = 0.
    H1: mean paired SI-SNRi difference != 0.
    """

    model_1_dir = get_data_dir(dataset_name=model_1)
    model_2_dir = get_data_dir(dataset_name=model_2)

    model_1_results_file = model_1_dir / "eval_results" / model_1_results_file
    model_2_results_file = model_2_dir / "eval_results" / model_2_results_file

    model_1_config = MisophoniaANCConfig.from_yaml(model_1_dir / "config.yaml")
    model_2_config = MisophoniaANCConfig.from_yaml(model_2_dir / "config.yaml")

    pred_names = {}
    for model_name, config in zip((model_1, model_2), (model_1_config, model_2_config)):
        if config.model_params.get("ground_truth_target", None) == "clean_mix":
            pred_names[model_name] = "x"
        else:
            pred_names[model_name] = "x_simple"

    if not model_1_results_file.exists():
        raise FileNotFoundError(f"Results file for first model not found: {model_1_results_file}")

    if not model_2_results_file.exists():
        raise FileNotFoundError(f"Results file for second model not found: {model_2_results_file}")

    with open(model_1_results_file, "r") as f:
        model_1_results = json.load(f)

    with open(model_2_results_file, "r") as f:
        model_2_results = json.load(f)

    # Extract the relevant prediction type for each model.
    #
    # End-to-end model:
    #   (idx, "x")
    #
    # Extract-then-subtract model:
    #   (idx, "x_simple")
    model_1_scores = {
        sample["idx"]: sample["metrics"]["si_snr_improvement"]
        for sample in model_1_results
        if sample["pred_name"] == pred_names[model_1]
    }

    model_2_scores = {
        sample["idx"]: sample["metrics"]["si_snr_improvement"]
        for sample in model_2_results
        if sample["pred_name"] == pred_names[model_2]
    }

    # Pair samples by idx.
    model_1_ids = set(model_1_scores)
    model_2_ids = set(model_2_scores)

    common_ids = sorted(model_1_ids & model_2_ids)

    missing_from_model_1 = model_2_ids - model_1_ids
    missing_from_model_2 = model_1_ids - model_2_ids

    if not common_ids:
        raise ValueError("No matching sample idx values found between the two result files.")

    eliot.log_message(
        (f"Sample-level comparison: {model_1} (pred_name='x') vs {model_2} (pred_name='x_simple')"),
        level="info",
    )

    eliot.log_message(
        (f"Samples found: model_1={len(model_1_scores)}, model_2={len(model_2_scores)}, paired={len(common_ids)}"),
        level="info",
    )

    if missing_from_model_1:
        eliot.log_message(
            (f"{len(missing_from_model_1)} samples are present in model 2 but missing from model 1."),
            level="warning",
        )

    if missing_from_model_2:
        eliot.log_message(
            (f"{len(missing_from_model_2)} samples are present in model 1 but missing from model 2."),
            level="warning",
        )

    # Ensure that both arrays have exactly the same sample ordering.
    scores_1 = np.array(
        [model_1_scores[idx] for idx in common_ids],
        dtype=float,
    )

    scores_2 = np.array(
        [model_2_scores[idx] for idx in common_ids],
        dtype=float,
    )

    # Wilcoxon Signed-Rank Test
    t_stat, p_value = stats.wilcoxon(scores_1, scores_2)

    eliot.log_message(
        (f"Paired Wilcoxon Signed-Rank Test: t={t_stat:.6f}, p={p_value:.6g}, n={len(common_ids)}"),
        level="info",
    )


@app.command()
def dnsmos(
    name: Annotated[str, typer.Argument(..., help="Name of model directory.")],
    *,
    split: Annotated[str, typer.Option(..., help="Dataset split to evaluate.")] = "test",
    checkpoint: Annotated[str, typer.Option(..., help="Name of model checkpoint file to load.")] = "best_weights.pt",
    ema: Annotated[bool, typer.Option(..., help="Evaluate the EMA weights stored in the checkpoint.")] = False,
    pred_name: Annotated[
        str | None,
        typer.Option(
            ...,
            help="Model output to score (e.g. 'x', 'x_simple'). Defaults to 'x' for clean_mix models and 'x_simple' otherwise.",
        ),
    ] = None,
    speech_filter: Annotated[
        str,
        typer.Option(
            ...,
            help="Which samples to score: 'only' = all backgrounds are speech; "
            "'any' = at least one background contains speech (other non-speech backgrounds allowed).",
        ),
    ] = "only",
    personalized: Annotated[
        bool, typer.Option(..., help="Use personalized DNSMOS (penalizes interfering speakers). Not recommended here.")
    ] = False,
    normalize: Annotated[
        bool,
        typer.Option(..., help="Loudness-normalize mix, model output and clean mix to --target-lufs before scoring."),
    ] = True,
    target_lufs: Annotated[
        float, typer.Option(..., help="Integrated loudness (LUFS) every source is normalized to.")
    ] = benchmarks.DNSMOS_TARGET_LUFS,
    exclude_clipped: Annotated[
        bool,
        typer.Option(
            ...,
            help="Skip samples where any source exceeds full scale after normalization (keeps the comparison paired).",
        ),
    ] = False,
    batch_size: Annotated[int | None, typer.Option(..., help="Batch size. Defaults to the model config.")] = None,
    num_workers: Annotated[int, typer.Option(..., help="Number of data loading workers.")] = 2,
    dnsmos_threads: Annotated[
        int | None, typer.Option(..., help="onnxruntime CPU threads for DNSMOS. Defaults to onnxruntime default.")
    ] = None,
    limit_samples: Annotated[
        int | None, typer.Option(..., help="Only look at this many samples (for testing).")
    ] = None,
    data_base_dir: Annotated[Path | None, typer.Option(..., help="Base directory to load preprocessed audio.")] = None,
    overwrite: Annotated[bool, typer.Option(..., help="Whether to overwrite existing results files.")] = False,
) -> None:
    """
    Compute DNSMOS (P.835 SIG/BAK/OVRL and P.808) on samples with speech in the background.

    With --speech-filter only (default), samples are kept only if all their background labels are speech (see
    benchmarks.SPEECH_BG_LABELS), since DNSMOS treats any non-speech sound as noise. With --speech-filter any, samples
    are kept if at least one background contains speech (benchmarks.SPEECH_PRESENCE_LABELS); other non-speech
    backgrounds then lower BAK for all sources. Speech babble does not count as speech in either mode. Besides the model output, the unprocessed mix (floor) and the clean mix
    target (ceiling) are scored so the model's scores can be interpreted. Results are grouped into
    all / trigger / control samples, and the number of samples used is reported for each group.

    DNSMOS depends on level, so by default all three sources are loudness-normalized to the same --target-lufs (one
    gain for both ears). Samples where a source exceeds full scale after normalization are counted, and skipped with
    --exclude-clipped.
    """
    speech_filters = {"only": benchmarks.is_speech_only_background, "any": benchmarks.has_speech_background}
    if speech_filter not in speech_filters:
        raise typer.BadParameter(f"--speech-filter must be one of {list(speech_filters)}, got '{speech_filter}'.")
    keep_sample = speech_filters[speech_filter]

    model_dir = get_data_dir(dataset_name=name, base_dir=data_base_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = MisophoniaANCConfig.from_yaml(model_dir / "config.yaml", defaults={"mlflow_experiment": name})

    checkpoint_name = f"{'ema_' if ema else ''}{checkpoint.replace('.pt', '')}"
    filename_prefix = f"{checkpoint_name}_{split}{f'_{limit_samples}samples' if limit_samples is not None else ''}"
    filename_prefix += f"_dnsmos_speech_{speech_filter}"
    if normalize:
        filename_prefix += f"_norm{target_lufs:g}lufs{'_noclip' if exclude_clipped else ''}"
    results_file = model_dir / "eval_results" / f"{filename_prefix}_results.json"
    aggregated_results_file = model_dir / "eval_results" / f"{filename_prefix}_aggregated_results.json"
    prepare_dir_or_file(results_file, overwrite=overwrite, is_dir=False)
    prepare_dir_or_file(aggregated_results_file, overwrite=overwrite, is_dir=False)

    model, model_metadata = MisophoniaANCNet.from_config(
        config, checkpoint=model_dir / "checkpoints" / checkpoint, device=device
    )
    if ema:
        if model_metadata.get("ema_model") is None:
            raise ValueError(f"EMA model not found in checkpoint {checkpoint} for model {name}.")
        model.load_state_dict(model_metadata["ema_model"].model.state_dict())
    model.eval()

    if pred_name is None:
        pred_name = "x" if model.ground_truth_target == "clean_mix" else "x_simple"
    eliot.log_message(
        f"Scoring model output '{pred_name}' with DNSMOS "
        f"({speech_filter=}, {personalized=}, {normalize=}, {target_lufs=}, {exclude_clipped=}).",
        level="info",
    )

    dataset_split_dir = model_dir / "webdataset" / split
    shards_split = tuple(dataset_split_dir.glob("data-*.tar"))
    if len(shards_split) == 0:
        raise FileNotFoundError(f"No data shards found for split {split} at {dataset_split_dir}.")
    log_dataset_config_diffs(config, dataset_split_dir / "metadata.json", split)
    split_loader = make_dataloader(
        shards_split,
        batch_size=batch_size if batch_size is not None else config.batch_size,
        num_workers=num_workers,
        include_metadata=True,
        include_clean_mix=True,
        include_isolated_trigger=False,
        max_length=(
            config.dataset_splits[split].generated_config.get("max_length")
            if split in config.dataset_splits and config.dataset_splits[split].generated_config is not None
            else None
        ),
        stereo_to_mono=config.stereo_to_mono,
        limit=limit_samples,
        drop_last=False,
    )

    n_seen = 0
    n_any_speech = 0
    n_speech_only = 0
    n_clipped_samples = 0  # Samples where at least one source exceeds full scale after normalization
    n_clipped_by_source = {"model": 0, "mix": 0, "clean_mix": 0}
    rows = []
    with torch.no_grad():
        for batch in split_loader:
            # With stereo_to_mono every sample appears once per channel, so look at every other metadata entry.
            batch_metadata = batch["metadata"][::2] if config.stereo_to_mono else batch["metadata"]
            keep = [keep_sample(m["bg_categories"]) for m in batch_metadata]
            n_seen += len(batch_metadata)
            n_any_speech += sum(benchmarks.has_speech_background(m["bg_categories"]) for m in batch_metadata)
            n_speech_only += sum(benchmarks.is_speech_only_background(m["bg_categories"]) for m in batch_metadata)
            if not any(keep):
                continue  # Skip running the model when nothing in the batch qualifies

            inputs = batch["inputs"]
            inputs["mix"] = inputs["mix"].to(device)
            inputs["label_vector"] = inputs["label_vector"].to(device)
            inputs["is_control"] = inputs["is_control"].to(device)
            output = model(inputs)
            if config.stereo_to_mono:
                batch = to_stereo_batch(batch)
                output = to_stereo_output(output)
            if pred_name not in output:
                raise ValueError(f"Model output '{pred_name}' not found. Available outputs: {list(output)}")

            for i, keep_i in enumerate(keep):
                if not keep_i:
                    continue
                metadata = batch["metadata"][i]
                sample_rate = metadata.get("sample_rate", SAMPLE_RATE)
                valid_len = int(batch["audio_lens"][i].item())
                audio = {
                    "model": output[pred_name][i, :, :valid_len],
                    "mix": batch["inputs"]["mix"][i, :, :valid_len],
                    "clean_mix": batch["clean_mix"][i, :, :valid_len],
                }
                levels = None
                if normalize:
                    levels = {}
                    for source, wav in audio.items():
                        audio[source], levels[source] = benchmarks.loudness_normalize(wav, sample_rate, target_lufs)
                    clipped_sources = [source for source, level in levels.items() if level["clipped"]]
                    for source in clipped_sources:
                        n_clipped_by_source[source] += 1
                    if clipped_sources:
                        n_clipped_samples += 1
                        if exclude_clipped:
                            continue
                scores = {
                    source: benchmarks.compute_dnsmos(
                        wav, sample_rate, personalized=personalized, num_threads=dnsmos_threads
                    )
                    for source, wav in audio.items()
                }
                rows.append(
                    {
                        "idx": batch["idxs"][i],
                        "uuid": metadata.get("uuid"),
                        "fg_categories": metadata.get("fg_categories"),
                        "bg_categories": metadata.get("bg_categories"),
                        "is_trigger": bool(metadata.get("is_trigger")),
                        "sample_length": valid_len,
                        "scores": scores,
                        "levels": levels,
                    }
                )
            eliot.log_message(f"DNSMOS: {len(rows)} samples scored out of {n_seen} seen.", level="debug")

    with results_file.open("w") as f:
        json.dump(rows, f)

    aggregated = {
        "model_name": name,
        "checkpoint": checkpoint,
        "ema": ema,
        "split": split,
        "pred_name": pred_name,
        "personalized": personalized,
        "git_sha": get_git_sha(),
        "timestamp": datetime.now().isoformat(),
        "speech_filter": speech_filter,
        "speech_only_labels": sorted(benchmarks.SPEECH_BG_LABELS),
        "speech_presence_labels": sorted(benchmarks.SPEECH_PRESENCE_LABELS),
        "n_samples_in_split_seen": n_seen,
        "n_samples_with_any_speech_background": n_any_speech,
        "n_samples_speech_only_background": n_speech_only,
        "normalize": normalize,
        "target_lufs": target_lufs if normalize else None,
        "exclude_clipped": exclude_clipped,
        "n_samples_clipped_after_normalization": n_clipped_samples if normalize else None,
        "n_clipped_after_normalization_by_source": n_clipped_by_source if normalize else None,
        "n_samples_used_for_dnsmos": len(rows),
        "sources": {
            "model": f"model output '{pred_name}'",
            "mix": "unprocessed input mix (floor)",
            "clean_mix": "ground truth: mix without the trigger (ceiling)",
        },
        "results": benchmarks.aggregate_dnsmos(rows, sources=("model", "mix", "clean_mix"), reference_sources=("mix",))
        if len(rows) > 0
        else None,
    }
    with aggregated_results_file.open("w") as f:
        json.dump(aggregated, f, indent=4)

    eliot.log_message(
        f"DNSMOS computed on {len(rows)} samples with --speech-filter {speech_filter} "
        f"(of {n_seen} {split} samples: {n_any_speech} contain any speech background, "
        f"{n_speech_only} have speech-only backgrounds).",
        level="info",
    )
    if normalize and n_clipped_samples > 0:
        eliot.log_message(
            f"{n_clipped_samples} speech samples exceed full scale after normalizing to {target_lufs} LUFS "
            f"(by source: {n_clipped_by_source}); "
            + ("they were excluded." if exclude_clipped else "they are included; use --exclude-clipped to skip them."),
            level="warning",
        )
    if len(rows) > 0:
        for group in ("all", "trigger", "control"):
            group_res = aggregated["results"][group]
            if group_res["n_samples"] == 0:
                continue
            summary = ", ".join(
                f"{source}: SIG={group_res[source]['sig']['mean']:.3f} BAK={group_res[source]['bak']['mean']:.3f}"
                for source in ("model", "mix", "clean_mix")
            )
            eliot.log_message(f"[{group}, n={group_res['n_samples']}] {summary}", level="info")
    else:
        eliot.log_message(f"No samples matched --speech-filter {speech_filter}.", level="warning")
    eliot.log_message(f"Saved DNSMOS results to {results_file} and {aggregated_results_file}", level="info")


@app.command()
def export_samples(
    name: Annotated[str, typer.Argument(..., help="Name of model directory.")],
    *,
    keys: Annotated[
        list[str],
        typer.Option(..., "--key", help="Sample key (the 'idx' in the eval results file, e.g. 000002704). Repeatable."),
    ],
    split: Annotated[str, typer.Option(..., help="Dataset split the samples belong to.")] = "test",
    checkpoint: Annotated[str, typer.Option(..., help="Name of model checkpoint file to load.")] = "best_weights.pt",
    ema: Annotated[bool, typer.Option(..., help="Use the EMA weights stored in the checkpoint.")] = False,
    audio_format: Annotated[str, typer.Option(..., help="Audio file format: 'flac' or 'wav'.")] = "flac",
    data_base_dir: Annotated[Path | None, typer.Option(..., help="Base directory to load preprocessed audio.")] = None,
    overwrite: Annotated[bool, typer.Option(..., help="Whether to overwrite existing exported files.")] = False,
) -> None:
    """
    Export the mix, clean mix, isolated trigger and model output(s) of specific samples without a full evaluation.

    Scans the split's shards for the given keys (only matching samples are decoded), runs the model on those samples
    only, saves the audio, and recomputes SI-SNRi so it can be checked against the evaluation results file.
    """
    import soundfile as sf
    import webdataset as wds

    from ._utils import calculate_default_metrics, make_custom_collate_fn

    if audio_format not in ("flac", "wav"):
        raise typer.BadParameter(f"--audio-format must be 'flac' or 'wav', got '{audio_format}'.")
    wanted = {key.zfill(9) for key in keys}

    model_dir = get_data_dir(dataset_name=name, base_dir=data_base_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = MisophoniaANCConfig.from_yaml(model_dir / "config.yaml", defaults={"mlflow_experiment": name})

    checkpoint_name = f"{'ema_' if ema else ''}{checkpoint.replace('.pt', '')}"
    out_dir = model_dir / "samples" / "exported" / checkpoint_name / split
    out_dir.mkdir(parents=True, exist_ok=True)

    model, model_metadata = MisophoniaANCNet.from_config(
        config, checkpoint=model_dir / "checkpoints" / checkpoint, device=device
    )
    if ema:
        if model_metadata.get("ema_model") is None:
            raise ValueError(f"EMA model not found in checkpoint {checkpoint} for model {name}.")
        model.load_state_dict(model_metadata["ema_model"].model.state_dict())
    model.eval()

    shards = sorted(str(p) for p in (model_dir / "webdataset" / split).glob("data-*.tar"))
    if len(shards) == 0:
        raise FileNotFoundError(f"No data shards found for split {split} at {model_dir / 'webdataset' / split}.")
    eliot.log_message(f"Scanning {len(shards)} shards of split {split} for keys {sorted(wanted)}...", level="info")
    data = (
        wds.WebDataset(shards, shardshuffle=False, empty_check=False)
        .select(lambda sample: sample["__key__"] in wanted)  # Filter before decoding the audio
        .decode("torch")
        .batched(
            1,
            collation_fn=make_custom_collate_fn(
                include_metadata=True,
                include_isolated_trigger=True,
                include_clean_mix=True,
                max_length=(
                    config.dataset_splits[split].generated_config.get("max_length")
                    if split in config.dataset_splits and config.dataset_splits[split].generated_config is not None
                    else None
                ),
                stereo_to_mono=config.stereo_to_mono,
            ),
            partial=True,
        )
    )

    def _write(audio: torch.Tensor, path: Path, sample_rate: int) -> None:
        prepare_dir_or_file(path, overwrite=overwrite, is_dir=False)
        sf.write(path, audio.detach().cpu().float().numpy().T, samplerate=sample_rate, subtype="PCM_24")

    exported = []
    with torch.no_grad():
        for batch in data:
            inputs = batch["inputs"]
            inputs["mix"] = inputs["mix"].to(device)
            inputs["label_vector"] = inputs["label_vector"].to(device)
            inputs["is_control"] = inputs["is_control"].to(device)
            output = model(inputs)
            if config.stereo_to_mono:
                batch = to_stereo_batch(batch)
                output = to_stereo_output(output)

            key = batch["idxs"][0]
            metadata = batch["metadata"][0]
            sample_rate = metadata.get("sample_rate", SAMPLE_RATE)
            valid_len = int(batch["audio_lens"][0].item())
            mix = batch["inputs"]["mix"][0, :, :valid_len].cpu()
            clean_mix = batch["clean_mix"][0, :, :valid_len]
            isolated_trigger = batch["isolated_trigger"][0, :, :valid_len]
            target = clean_mix if model.ground_truth_target == "clean_mix" else isolated_trigger

            files = {}
            for source, audio in (("mix", mix), ("clean_mix", clean_mix), ("isolated_trigger", isolated_trigger)):
                path = out_dir / f"sample_{key}_{source}.{audio_format}"
                _write(audio, path, sample_rate)
                files[source] = path.name

            metrics = {}
            for pred_name, pred in output.items():
                pred_i = pred[0, :, :valid_len].cpu()
                path = out_dir / f"sample_{key}_{pred_name}.{audio_format}"
                _write(pred_i, path, sample_rate)
                files[pred_name] = path.name
                # Same target as in perform_eval: un-subtracted 'x' of isolated_trigger models vs isolated trigger
                pred_target = target if pred_name == "x" else clean_mix
                precomputed = metadata.get(
                    "mix_vs_isolated_trigger_metrics"
                    if pred_name == "x" and model.ground_truth_target == "isolated_trigger"
                    else "mix_vs_clean_mix_metrics"
                )
                metrics[pred_name] = {
                    # As in perform_eval: improvement relative to the precomputed mix metrics, if available
                    "si_snr_improvement": calculate_default_metrics(
                        pred_i, pred_target, mix=mix if precomputed is None else None, mix_metrics=precomputed
                    )["si_snr_improvement"],
                    # Recomputed from the decoded mix (may differ marginally due to 24-bit FLAC storage)
                    "si_snr_improvement_recomputed_mix": calculate_default_metrics(pred_i, pred_target, mix=mix)[
                        "si_snr_improvement"
                    ],
                }

            exported.append(
                {
                    "idx": key,
                    "fg_categories": metadata.get("fg_categories"),
                    "bg_categories": metadata.get("bg_categories"),
                    "is_trigger": metadata.get("is_trigger"),
                    "sample_rate": sample_rate,
                    "sample_length": valid_len,
                    "files": files,
                    "metrics": metrics,
                }
            )
            si_snri = ", ".join(f"{p}: {m['si_snr_improvement']:.2f} dB" for p, m in metrics.items())
            eliot.log_message(
                f"Exported {key} (fg={metadata.get('fg_categories')}, bg={metadata.get('bg_categories')}): "
                f"SI-SNRi {si_snri}",
                level="info",
            )
            if len(exported) == len(wanted):
                break  # Found everything; no need to scan the remaining shards

    missing = wanted - {e["idx"] for e in exported}
    if missing:
        eliot.log_message(f"Keys not found in split {split}: {sorted(missing)}", level="error")

    summary_file = out_dir / f"export_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    with summary_file.open("w") as f:
        json.dump(
            {
                "model_name": name,
                "checkpoint": checkpoint,
                "ema": ema,
                "split": split,
                "git_sha": get_git_sha(),
                "samples": exported,
                "missing_keys": sorted(missing),
            },
            f,
            indent=4,
        )
    eliot.log_message(
        f"Saved {len(exported)} exported samples to {out_dir} (summary: {summary_file.name})", level="info"
    )


@app.command()
def complexity(
    name: Annotated[str, typer.Argument(..., help="Name of model directory.")],
    *,
    checkpoint: Annotated[
        str, typer.Option(..., help="Name of model checkpoint file to load. 'init' for a random model.")
    ] = "best_weights.pt",
    seconds: Annotated[float, typer.Option(..., help="Length of the offline (whole-clip) input in seconds.")] = 1.0,
    threads: Annotated[int, typer.Option(..., help="Number of CPU threads used by torch.")] = 1,
    warm_up: Annotated[int, typer.Option(..., help="Number of warm-up forward passes before timing.")] = 10,
    repeats: Annotated[int, typer.Option(..., help="Number of timed forward passes.")] = 100,
    include_subtraction: Annotated[
        bool, typer.Option(..., help="Include registered subtraction methods (from config) in the measurement.")
    ] = False,
    data_base_dir: Annotated[Path | None, typer.Option(..., help="Base directory to load preprocessed audio.")] = None,
    overwrite: Annotated[bool, typer.Option(..., help="Whether to overwrite an existing results file.")] = False,
) -> None:
    """
    Measure model complexity (FLOPs, GMACs, parameters) and CPU latency.

    Runs on CPU only. Reports two settings:
      - offline: one forward pass over `seconds` of audio.
      - streaming: one forward pass over a single chunk of dec_chunk_size * L samples (+ lookahead) with context
        buffers, i.e. how the model would run on a device. Per-second numbers are scaled from one chunk.
    FLOPs count matmul/conv/attention ops (1 MAC = 2 FLOPs), excluding element-wise ops.
    """
    model_dir = get_data_dir(dataset_name=name, base_dir=data_base_dir)
    config = MisophoniaANCConfig.from_yaml(model_dir / "config.yaml", defaults={"mlflow_experiment": name})
    device = torch.device("cpu")
    torch.set_num_threads(threads)

    checkpoint_name = checkpoint.replace(".pt", "")
    results_file = model_dir / "eval_results" / f"{checkpoint_name}_complexity.json"
    prepare_dir_or_file(results_file, overwrite=overwrite, is_dir=False)

    checkpoint_file = None if checkpoint == "init" else model_dir / "checkpoints" / checkpoint
    model, _ = MisophoniaANCNet.from_config(config, checkpoint=checkpoint_file, device=device)
    model.eval()
    if not include_subtraction:
        model._subtraction_methods = {}  # Only measure the network itself

    hp = model.hyperparameters
    channels = hp["audio_channels"]
    sample_rate = SAMPLE_RATE
    # A mono model applied to binaural audio has to run once per ear.
    runs_per_binaural_input = 2 if (channels == 1 and config.stereo_to_mono) else 1

    label_vector = torch.zeros(1, hp["label_len"])
    label_vector[0, 0] = 1.0

    def _inputs(num_samples: int) -> dict[str, torch.Tensor]:
        return {
            "mix": 0.1 * torch.randn(1, channels, num_samples),
            "label_vector": label_vector,
            "is_control": torch.zeros(1),
        }

    # Offline: whole clip
    offline_samples = int(round(seconds * sample_rate))
    offline_inputs = _inputs(offline_samples)
    offline_flops, offline_per_module = benchmarks.count_flops(model, (offline_inputs,))
    offline_latency = benchmarks.time_forward(lambda: model(offline_inputs), warm_up=warm_up, repeats=repeats)

    # Streaming: one chunk with context buffers (as in Semantic Hearing's streaming inference)
    chunk_samples = hp["dec_chunk_size"] * hp["L"]
    lookahead_samples = 2 * hp["L"] if hp["lookahead"] else 0
    stream_inputs = _inputs(chunk_samples + lookahead_samples)
    buffers = list(model.init_buffers(1, device))

    def _stream_step() -> torch.Tensor:
        out, *new_buffers = model(
            stream_inputs, init_enc_buf=buffers[0], init_dec_buf=buffers[1], init_out_buf=buffers[2], pad=False
        )
        buffers[:] = new_buffers
        return out["x"]

    with torch.no_grad():
        stream_out_samples = int(_stream_step().shape[-1])
    buffers[:] = list(model.init_buffers(1, device))
    stream_flops, stream_per_module = benchmarks.count_flops(
        model,
        (stream_inputs,),
        {"init_enc_buf": buffers[0], "init_dec_buf": buffers[1], "init_out_buf": buffers[2], "pad": False},
    )
    buffers[:] = list(model.init_buffers(1, device))
    stream_latency = benchmarks.time_forward(_stream_step, warm_up=warm_up, repeats=repeats)
    chunk_ms = chunk_samples / sample_rate * 1000
    chunks_per_second = sample_rate / chunk_samples

    def _per_second(flops: float, scale: float) -> dict[str, float]:
        flops_per_s = flops * scale * runs_per_binaural_input
        return {"gflops_per_s": flops_per_s / 1e9, "gmacs_per_s": flops_per_s / 2 / 1e9}

    results = {
        "model_name": name,
        "checkpoint": checkpoint,
        "git_sha": get_git_sha(),
        "timestamp": datetime.now().isoformat(),
        "hardware": {
            "device": "cpu",
            "cpu": benchmarks.cpu_name(),
            "torch_threads": threads,
            "torch_version": torch.__version__,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        },
        "model": {
            "params_millions": model_size(model),
            "hyperparameters": hp,
            "sample_rate": sample_rate,
            "audio_channels": channels,
            "runs_per_binaural_input": runs_per_binaural_input,
            "subtraction_included": include_subtraction,
        },
        "flop_counting_note": "torch.utils.flop_counter.FlopCounterMode; matmul/conv/attention only; 1 MAC = 2 FLOPs.",
        "offline": {
            "input_seconds": offline_samples / sample_rate,
            "flops": offline_flops,
            "gflops": offline_flops / 1e9,
            "gmacs": offline_flops / 2 / 1e9,
            **_per_second(offline_flops, sample_rate / offline_samples),
            "flops_per_module": offline_per_module,
            "latency": offline_latency,
            "real_time_factor": offline_latency["median_ms"] * runs_per_binaural_input / (seconds * 1000),
        },
        "streaming": {
            "chunk_samples": chunk_samples,
            "lookahead_samples": lookahead_samples,
            "output_samples_per_chunk": stream_out_samples,
            "chunk_ms": chunk_ms,
            "algorithmic_latency_ms": (chunk_samples + lookahead_samples) / sample_rate * 1000,
            "flops_per_chunk": stream_flops,
            "gmacs_per_chunk": stream_flops / 2 / 1e9,
            **_per_second(stream_flops, chunks_per_second),
            "flops_per_module": stream_per_module,
            "latency_per_chunk": stream_latency,
            "real_time_factor": stream_latency["median_ms"] * runs_per_binaural_input / chunk_ms,
        },
    }
    with results_file.open("w") as f:
        json.dump(results, f, indent=4)

    eliot.log_message(
        f"Complexity of {name} ({checkpoint}) on {results['hardware']['cpu']} with {threads} thread(s): "
        f"params={results['model']['params_millions']:.3f}M | "
        f"offline: {results['offline']['gmacs_per_s']:.3f} GMAC/s, {results['offline']['gflops_per_s']:.3f} GFLOP/s, "
        f"RTF={results['offline']['real_time_factor']:.3f} | "
        f"streaming: {results['streaming']['gmacs_per_s']:.3f} GMAC/s, {results['streaming']['gflops_per_s']:.3f} GFLOP/s, "
        f"{stream_latency['median_ms']:.2f} ms per {chunk_ms:.2f} ms chunk, RTF={results['streaming']['real_time_factor']:.3f}",
        level="info",
    )
    eliot.log_message(f"Saved complexity results to {results_file}", level="info")


if __name__ == "__main__":
    app()
