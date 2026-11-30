"""
Pure logic for preparing the serving artifacts attached to a training run.

No file I/O and no MLflow here — attach_artifacts.py does the reading and
logging. Keeping this logic pure makes it easy to unit-test, and it holds
the safety checks that stop us attaching the wrong calibration to a run.
"""


def build_breed_to_species(
    manifest_records: list[dict], label_map: dict[str, int]
) -> dict[str, str]:
    """Derive {breed: "cat" | "dog"} from the manifest records.

    Fails early if a breed maps to two different species, or if the species
    map and the label map don't cover exactly the same breeds — either would
    otherwise surface later as a KeyError on a live /predict request.
    """
    breed_to_species: dict[str, str] = {}
    for record in manifest_records:
        breed, species = record["breed"], record["species"]
        if breed_to_species.setdefault(breed, species) != species:
            raise ValueError(
                f"Breed '{breed}' appears with more than one species in the manifest."
            )

    if set(breed_to_species) != set(label_map):
        only_in_species = sorted(set(breed_to_species) - set(label_map))
        only_in_label_map = sorted(set(label_map) - set(breed_to_species))
        raise ValueError(
            "Manifest breeds and label map breeds differ. "
            f"Only in manifest: {only_in_species}; only in label map: {only_in_label_map}."
        )

    return dict(sorted(breed_to_species.items()))


def check_calibration_matches_run(
    run_params: dict[str, str],
    run_metrics: dict[str, float],
    calibration: dict,
    tolerance: float,
) -> None:
    """Raise ValueError unless the calibration results plausibly describe
    this run's checkpoint.

    Calibration ran against a checkpoint file, not against an MLflow run, so
    nothing structural ties the two together. Two runs of the same backbone
    differ by as little as one validation image in accuracy, so comparing the
    calibration's overall accuracy with the run's best_val_top1 is what
    catches "calibrated a different checkpoint than the one being registered".
    """
    run_backbone = run_params.get("backbone")
    if run_backbone != calibration["backbone"]:
        raise ValueError(
            f"Backbone mismatch: run trained '{run_backbone}', "
            f"but the calibration results are for '{calibration['backbone']}'."
        )

    run_accuracy = run_metrics["best_val_top1"]
    calibration_accuracy = calibration["overall_accuracy"]
    if abs(run_accuracy - calibration_accuracy) > tolerance:
        raise ValueError(
            "Accuracy mismatch: the run's best_val_top1 is "
            f"{run_accuracy:.4f}, but the calibration results report an overall "
            f"accuracy of {calibration_accuracy:.4f} (tolerance {tolerance}). "
            "The calibration was probably computed on a different checkpoint."
        )


def calibration_to_params_and_metrics(calibration: dict) -> tuple[dict, dict]:
    """Split the calibration results into MLflow params and metrics.

    The learned temperature and the chosen threshold are decisions the model
    ships with, so they are params. ECE, coverage and selective accuracy are
    measured results, so they are metrics (the rubric's comparison columns).
    """
    params = {
        "temperature": calibration["temperature"],
        "abstention_threshold": calibration["threshold"],
        "target_selective_accuracy": calibration["target_selective_accuracy"],
    }
    metrics = {
        "ece_before_calibration": calibration["ece_before"],
        "ece_after_calibration": calibration["ece_after"],
        "coverage": calibration["coverage"],
        "selective_accuracy": calibration["selective_accuracy"],
    }
    return params, metrics