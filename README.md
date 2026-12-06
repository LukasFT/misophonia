# Misophonia ANC dataset and model

## Abstract:

>Misophonia is a condition in which specific everyday sounds, such as chewing, breathing, and typing, provoke strong negative emotional and physiological reactions. Although these trigger sounds can substantially impair daily functioning, assistive technologies tailored to misophonia remain limited. Selective Active Noise Control (ANC) offers a promising approach by suppressing only unwanted trigger sounds while preserving the surrounding auditory environment. However, existing selective ANC systems have not been adapted to misophonia.
>
>This work adapts a selective ANC system inspired by *Semantic Hearing* to misophonia triggers. We trained a mask-estimation based model on a synthetic binaural dataset containing common misophonia trigger sounds overlaid on background scenes. Two suppression formulations were evaluated: an extract-and-subtract approach, in which the model estimates the trigger signal before removal, and an end-to-end approach, in which the model directly predicts a trigger-free output. To identify effective training strategies, we first examined the impact of dataset composition, data augmentation, training stabilization techniques, and model design choices.
>
>The best-performing model was an end-to-end suppression system, achieving a mean Signal-invariant Signal-to-Noise improvement (Si-SNRi) of 9.69 dB on the test set. Direct suppression outperformed extract-and-subtract methods, suggesting that explicit subtraction introduces additional error. Performance varied substantially across and within trigger categories. Categories such as throat clearing and knife cutting proved easier to suppress whereas chewing and human breathing were more difficult. In a deeper analysis we found that temporal structure of trigger sounds was a stronger predictor of suppression difficulty than their spectral characteristics.
>
>Overall, the results demonstrate that selective suppression of common misophonia triggers is feasible and establish a concrete starting point for misophonia-focused ANC. That being said, we did not identify the source of variability in performance and our reported metrics do not directly reflect the perceptual usefulness of the models. We leave these topics for future work.

[See our thesis submission for more information](Misophonia_Thesis.pdf)

Authors: Lukas Frimer Thorlander, Tonio Ermakoff.

---

## Examples

The following examples illustrate the varied performance of the model.

### Suppressing throat clearing from a drawer closing sound

In this example the throat clearing is almost entirely removed, while the drawer closing sound is preserved in both ears. This example is discussed on p. 39 of the [thesis](Misophonia_Thesis.pdf#page=39).

**SI-SNRi: 19.71 dB**

![Waveforms of the input mixture, ground-truth clean mixture and model output for the throat clearing example](media/good_example_waveform.png)

**Input mixture**

<!-- TODO: upload audio_examples_wav/sample_000002704_mix.wav via the GitHub editor and replace this line with the generated link -->

**Ground-truth clean mixture**

<!-- TODO: upload audio_examples_wav/sample_000002704_clean_mix.wav via the GitHub editor and replace this line with the generated link -->

**Model output**

<!-- TODO: upload audio_examples_wav/sample_000002704_x.wav via the GitHub editor and replace this line with the generated link -->

---

### Suppressing human breathing from zipper and wind chime sounds

In this example the zipper sounds are preserved, but much of the breathing remains in the model output, particularly between 1 and 2 seconds. This example is discussed on p. 67 of the [thesis](Misophonia_Thesis.pdf#page=67).

**SI-SNRi: 2.36 dB**

![Waveforms of the input mixture, ground-truth clean mixture and model output for the human breathing example](media/bad_example_waveform.png)

**Input mixture**

<!-- TODO: upload audio_examples_wav/sample_000002726_mix.wav via the GitHub editor and replace this line with the generated link -->

**Ground-truth clean mixture**

<!-- TODO: upload audio_examples_wav/sample_000002726_clean_mix.wav via the GitHub editor and replace this line with the generated link -->

**Model output**

<!-- TODO: upload audio_examples_wav/sample_000002726_x.wav via the GitHub editor and replace this line with the generated link -->

<!-- Previous examples, commented out:

### Suppressing plastic crumpling from an electric guitar sound

In this example the electric guitar sound is well-preserved. Faint artifacts from the plastic crumpling remain but are largely unrecognizable.

**SI-SNRi: 23.18 dB**

**Input mixture**

https://github.com/user-attachments/assets/4094e97a-61a9-4391-a3c6-3981bd80db49

**Ground-truth clean mixture**

https://github.com/user-attachments/assets/b22e019d-9de5-4be6-a330-43c6c94bd95c

**Model output**

https://github.com/user-attachments/assets/1955f116-b075-42a0-b032-ba635de53b12

---

### Suppressing human breathing from a trumpet sound

In this example the breathing sounds are suppressed, but noticeable distortion is applied to the trumpet sound.

**SI-SNRi: 10.18 dB**

**Input mixture**

https://github.com/user-attachments/assets/f8604f02-3978-4aa5-b390-a657194797b8

**Ground-truth clean mixture**

https://github.com/user-attachments/assets/5ec6416d-8972-42f9-9277-0e57c79e2a85

**Model output**

https://github.com/user-attachments/assets/525766e7-faee-4395-b882-085458bb3949

---

### Suppressing water drops from skateboard and clock sounds

In this example the model mistakes confuses the water drops with the ticking of the clock and suppresses the clock sounds and preserving the water drops.

**SI-SNRi: -4.63 dB**

**Input mixture**

https://github.com/user-attachments/assets/842bef87-defa-449c-bb33-3085c9666173

**Ground-truth clean mixture**

https://github.com/user-attachments/assets/a1c2570e-69fd-4ec7-9d6c-b6a1f65e4328

**Model output**

https://github.com/user-attachments/assets/3e307024-3b61-424a-a020-cccb2f5c2cd1

-->

## Getting Started

To get started easily, we recommend using the provided DevContainer configuration. This allows you to set up a consistent development environment with all necessary dependencies. To do this, ensure you have the following installed:

- Docker
- VS Code
- DevContainer Extension

## Misophonia Dataset

The first large-scale, open-access binaural dataset for misphonia trigger selective Active Noise Cancellation. This repo contains the pipeline used to generate on-the-fly, binaural misophonia mixtures, as well as the ```canonical v-1 dataset``` of 30k samples. Reproduction of our work, or use of the pipeline for original endeavors is described below. The pipeline includes source data from FSD50K, ESC-50, and FOAMS datasets. Additional source data can be introduced by creating a class that abides by the `SourceData` interface in `misophonia_dataset/interface.py`.

A detailed report of this project is included in `Misophonia_Dataset_Report.pdf`.


### Using the dataset in Python

To use the dataset in Python, you have two options. You can use the canonical version with the `PremadeMisophoniaDataset` class. Or you can generate your own on the fly using the `MisophoniaDatasetGenerator` class.


#### Initializing the canonical dataset

Currently, we have not set up a way to distribute the dataset efficiently (TODO). Please contact misophonia.dataset@lftm.org to get access to the data files.

```python
from misophonia_dataset.misophonia_dataset import PremadeMisophoniaDataset

dataset_name = "canonical-v1"  # Or use "demo-v1" for the small sample dataset distributed with this repo
dataset = PremadeMisophoniaDataset(dataset_name, base_save_dir="path/to/data/dir")
split = dataset.get_split("train")
```


#### Initializing a dataset generated on-the-fly

```python
from misophonia_dataset.source_data.esc50 import Esc50Dataset
from misophonia_dataset.source_data.foams import FoamsDataset
from misophonia_dataset.source_data.fsd50k import Fsd50kDataset
from misophonia_dataset.misophonia_dataset import GeneratedMisophoniaDataset

data_dir = "path/to/data/dir"
source_data = (
    Esc50Dataset(save_dir=data_dir),
    FoamsDataset(save_dir=data_dir),
    Fsd50kDataset(save_dir=data_dir),
)

for source in source_data:
    # Make sure the data is in the data_dir
    # Can also be done using the CLI (see below)
    source.download_data()

dataset = GeneratedMisophoniaDataset(source_data=source_data)
split = dataset.get_split("train", num_samples=10)  # See doctring for more details on options
```

Note: You can also use the CLI or the `PremadeMisophoniaDataset.save_split` method to generate and save a custom dataset to disk for later use.


#### Iterating over dataset items

Using either of the two options above, you can iterate over the dataset as follows:

```python
for item in split:
    print(item)  # See details about this in misophonia_dataset.interface.MisophoniaItem

    is_trigger = item.is_trigger  # True if the mixture contains misophonia trigger sounds
    mix = item.get_mix_audio()  # A numpy array with binaural audio
    ground_truth = item.get_ground_truth_audio()  # A numpy array of the same dimentionality with only the binaural trigger sounds (if any)

    # Your own logic to train a model to predict the isolated triggers (ground_truth) from the entire mix (mix)
```

### Using the dataset CLI

You can use the CLI to run scripts. See more details by running:

```bash
python -m misophonia_dataset.main --help
```

#### Downloading Source Data
To download all the source data used to generate the dataset, run:

```bash
python -m misophonia_dataset.main download
```

This may take a while.

#### Reproducing the Canonical Dataset

To reproduce the canonical dataset splits, first download the source data as descibed above, then run the following commands:

```bash
python -m misophonia_dataset.main generate canonical-v1-reproduced test -n 3000 --seed 42 --add-experimental-pairs
python -m misophonia_dataset.main generate canonical-v1-reproduced val -n 7000 --seed 42
python -m misophonia_dataset.main generate canonical-v1-reproduced train -n 20000 --seed 42
```



## Misophonia ANC model
Training and evaluation of the selective ANC model are handled through the model CLI.

For detailed options and arguments, run:

```bash
python -m misophonia_anc.main preprocess --help
python -m misophonia_anc.main train --help
python -m misophonia_anc.main evaluate --help
python -m misophonia_anc.main cp_best_epoch --help
python -m misophonia_anc.main visualize_data --help
```

### Preprocessing

To preprocess the dataset into `data/model-v1` for training, run the following command from the project root:

```bash
python -m misophonia_anc.preprocess model-v1 --split train --split val --split test
```

A `config.yaml` file is required in `data/model-v1/`. This configuration file defines:

- Dataset generation parameters:
  - Number of binaural mixes per split
  - Trigger-to-control ratio
  - Desired SNR range
  - Number of background sounds per mix
  - Trigger subtraction methods for evaluation
- Training settings
  - Number of epochs
  - Batch size
  - Loss function
  - Trigger subtraction methods
- Model parameters
- Model hyperparameters

See `data/model-v1/config.yaml` for an example configuration.

Generated datasets for each split are compressed and saved under:

```text
data/model-v1/webdataset/<split-name>
```

### Training

Once the dataset has been generated and with a ready `config.yaml`, training can be started with:

```bash
python -m misophonia_anc.train model-v1
```

All major training settings are controlled through `config.yaml`.

For implementation details, see:

- `train_model` in `misophonia_anc/train.py`
- `MisophoniaANCNet` in `misophonia_anc/model.py`

At the end of each epoch, a checkpoint containing model weights and metadata is saved to:

```text
data/model-v1/checkpoints
```

If training is interrupted (for example during epoch 6), training can be resumed from epoch 5 with:

```bash
python -m misophonia_anc.train model-v1 --checkpoint weights_epoch_5.pt
```

Additional options:

- `--resume-mlflow` — Resume logging to an existing MLflow experiment
- `--reset-epoch` — Reset the epoch counter to `0`
- `--skip-subtraction` — Skip evaluation metrics based on subtraction methods

Subtraction methods are configured in `config.yaml` and implemented in:

```text
misophonia_anc/subtraction_methods.py
```

Using `--skip-subtraction` during training is generally not recommended.

After training, the epoch with the highest Si-SNRi is saved to a ```best_weights.pt``` file.

### Evaluation

Evaluation on the test set should be run with 

```bash
python -m misophonia_anc.evaluate model-v1 --split test
```

By default, evaluate looks for and runs on the ```best_weights.pt``` file. If you wish a evaluate a specific checkpoint, you can specifiy the model weight file with the ```--checkpoint``` flag.
