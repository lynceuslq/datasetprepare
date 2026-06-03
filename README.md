# datasetprepare

`datasetprepare.py` helps create a smaller, more evenly distributed dataset from a larger JSONL benchmark dataset. It is designed for model-training workflows where the original data may be strongly imbalanced across labels or regression-value ranges.

The script loads existing `train.jsonl`, `test.jsonl`, and `eval.jsonl` files, pools them together, selects a target number of datapoints with a more balanced label distribution, randomly repartitions the selected data into new train/test/eval splits, and writes the result back to JSONL files.

## What problem does this solve?

Large biological sequence datasets are often unevenly distributed. For example, in a regression task, most labels may cluster around common values, while rare high- or low-value examples are underrepresented. Training directly on such data can bias a model toward the dense label regions.

`datasetprepare.py` reduces this problem by:

1.  Counting examples by class or by regression-value bins.
2.  Prioritising underrepresented classes or bins during selection.
3.  Sampling from all bins/classes until the requested dataset size is reached.
4.  Re-splitting the selected records into train/test/eval sets according to the requested ratio.

## Supported task types

The main class is `DataPrepare`. It supports four label formats:

| Parameter   | Example                                     | Description                                             |
| ----------- | ------------------------------------------- | ------------------------------------------------------- |
| `task`      | `"expression_strength"`                     | Dataset name                                            |
| `data_dir`  | `"/mnt/data/benchmark"`                     | Parent directory containing train/test/eval JSONL files |
| `labeltype` | `"onedim_regression"`                       | Dataset label type                                      |
| `datarange` | `20000`                                     | Desired size of extracted dataset                       |
| `ratio`     | `{'train':0.8,'test':0.1,'eval':0.1}`       | Output split ratio                                      |
| `files`     | `['train.jsonl','test.jsonl','eval.jsonl']` | Input files                                             |
| `num_bins`  | `5`                                         | Number of bins for regression balancing                 |

## Input format

The input dataset should be stored as JSONL files. By default, the script looks for:

``` text
<data_dir>/<task>/eval.jsonl
<data_dir>/<task>/test.jsonl
<data_dir>/<task>/train.jsonl
```

Each line should be one JSON object. At minimum, every record must contain a `label` field. Sequence datasets usually also contain `sequence` and `name` fields.

Example for one-dimensional regression:

``` jsonl
{"sequence": "TTTGTTTGTCATTTGAGTGT...", "name": "Zm00001d034443_T001__Maize", "label": -2.1365252875644507}
{"sequence": "ACTAGGGATTTTTATTTTCCC...", "name": "Zm00001d039880_T001__Maize", "label": -2.570007443625398}
{"sequence": "GCTACTGAAATCGGACTGCT...", "name": "Zm00001d016199_T001__Maize", "label": -2.025089980248453}
```

For multidimensional tasks, `label` should be a list:

``` jsonl
{"sequence": "ATGC...", "name": "seq_001", "label": [0.12, -1.45, 2.31]}
```

## Installation and requirements

The script uses standard Python plus `numpy` and `pandas`.

``` bash
pip install numpy pandas
```

Place `datasetprepare.py` in your working directory or somewhere importable by Python.

## Quick start

``` python
import json
import numpy as np
import pandas as pd
import os

np.random.seed([3, 1415])

from datasetprepare import *

newtask = DataPrepare(
    task='terminator_strength_protoplast',
    data_dir='/mnt/data/agront-benchmark',
    labeltype='onedim_regression',
    datarange=20000
)

newtask.dataload()
newtask.prepare()
newtask.summarise()
newtask.distribution()
newtask.write_to('/mnt/data/newbenchmarkdata', 'terminator_strength_protoplast')
```

The output will be written to:

``` text
/mnt/data/newbenchmarkdata/terminator_strength_protoplast/train.jsonl
/mnt/data/newbenchmarkdata/terminator_strength_protoplast/test.jsonl
/mnt/data/newbenchmarkdata/terminator_strength_protoplast/eval.jsonl
```

## Full workflow

## Code workflow flowchart

The diagram below shows how `DataPrepare` pools the original dataset, estimates the label distribution, allocates a more balanced subset, and writes the new split files.

``` mermaid
flowchart TD
    A[Start: create DataPrepare task] --> B[dataload]
    B --> C[Read eval.jsonl, test.jsonl, train.jsonl]
    C --> D[Pool all records into one dictionary]
    D --> E[Randomly shuffle record indices]
    E --> F{Is original size < requested datarange?}
    F -- Yes --> G[Use original dataset size as datarange]
    F -- No --> H[Keep requested datarange]
    G --> I[Calculate output split sizes from ratio]
    H --> I

    I --> J[prepare]
    J --> K{labeltype}

    K -->|onedim_classification| L[Count records per class]
    K -->|onedim_regression| M[Build equal-width label bins and count records per bin]
    K -->|multidim_classification| N[Count records for each label dimension and class]
    K -->|multidim_regression| O[Build bins for each label dimension and count dimension-bin groups]

    L --> P[Sort groups from rarest to most common]
    M --> P
    N --> P
    O --> P

    P --> Q[Allocate records group by group]
    Q --> R{Group smaller than current target average?}
    R -- Yes --> S[Keep all available records from that rare group]
    R -- No --> T[Sample up to the current target average]
    S --> U[Update selected record list]
    T --> U
    U --> V{Reached datarange or allocation rounds finished?}
    V -- No --> Q
    V -- Yes --> W[Randomly reshuffle selected records]

    W --> X[Split selected records into train, test, eval]
    X --> Y[summarise / distribution]
    Y --> Z[write_to: export new JSONL files]
```

### Allocation logic in plain language

The code does not simply take a random subset. Instead, it first defines label groups, then gives priority to groups that have fewer examples.

For classification tasks, a group is a class label. For regression tasks, the label range is divided into equal-width bins, and each bin is treated like a group. For multidimensional labels, each label dimension is handled separately, so the allocation uses dimension/class groups for classification or dimension/bin groups for regression.

During allocation, groups are sorted from rarest to most common. Small groups are kept as much as possible, while large groups are capped by a moving average target. This is why the output dataset becomes more evenly distributed while still preserving real examples from the original dataset.

### 1. Create a `DataPrepare` task

``` python
newtask = DataPrepare(
    task='terminator_strength_protoplast',
    data_dir='/mnt/data/agront-benchmark',
    labeltype='onedim_regression',
    datarange=20000,
    ratio={'train': 0.8, 'test': 0.1, 'eval': 0.1},
    files=['eval.jsonl', 'test.jsonl', 'train.jsonl'],
    num_bins=5
)
```

Parameters:

| Parameter   | Description                                                  |
|------------------------------------|------------------------------------|
| `task`      | Name of the dataset folder inside `data_dir`                 |
| `data_dir`  | Parent directory containing the task folder                  |
| `labeltype` | One of the four supported label types listed above           |
| `datarange` | Target number of datapoints to extract                       |
| `ratio`     | Output split ratio. Default is 80% train, 10% test, 10% eval |
| `files`     | Input JSONL files to read from the task folder               |
| `num_bins`  | Number of bins for regression labels. Default is `5`         |

### 2. Load the original dataset

``` python
newtask.dataload()
```

This step:

-   Reads all files listed in `files` from `<data_dir>/<task>/`.
-   Combines them into one internal dictionary.
-   Randomly shuffles record indices.
-   Checks whether the requested `datarange` is larger than the original dataset size.
-   Calculates the expected output size of each split using `ratio`.

### 3. Select a more evenly distributed subset

``` python
original_distribution = newtask.prepare()
```

This is the main balancing step.

For one-dimensional classification, the code counts records per class and selects records from rare classes first.

For one-dimensional regression, the code:

1.  Finds the minimum and maximum label values.
2.  Divides the label range into `num_bins` equal-width bins.
3.  Counts examples in each bin.
4.  Selects records across bins to make the extracted dataset more evenly distributed.

For multidimensional classification and regression, the same idea is applied across each label dimension.

After selecting records, the script randomly repartitions them into output splits according to `ratio`.

### 4. Summarise the selected dataset

``` python
newtask.summarise()
```

This prints:

-   Output split names.
-   Number of selected samples.
-   Minimum and maximum sequence length, if records contain a `sequence` field.
-   Dataset split ratio.
-   Per-split label counts for one-dimensional classification tasks.

### 5. Inspect the new distribution

``` python
new_distribution = newtask.distribution()
```

This returns a `pandas.DataFrame` describing the distribution of the selected dataset.

For regression tasks, the returned table contains bin IDs, bin counts, and bin boundaries.

### 6. Write the new dataset

``` python
newtask.write_to('/mnt/data/newbenchmarkdata', 'terminator_strength_protoplast')
```

This creates a new output folder and writes one JSONL file per split:

``` text
<outdir>/<newtask>/train.jsonl
<outdir>/<newtask>/test.jsonl
<outdir>/<newtask>/eval.jsonl
```

If `newtask` is not provided, the original task name is reused.

# Examples

## Example 1: One-Dimensional Regression

Suitable for tasks where each sample has a single continuous label.

### Example input

```json
{"sequence":"ATGCATGC","label":1.25}
{"sequence":"CGTACGTA","label":-0.73}
{"sequence":"TTGCAAGC","label":2.14}
```

### Example code

```python
from datasetprepare import *

newtask = DataPrepare(
    task='expression_strength',
    data_dir='/mnt/data/benchmark',
    labeltype='onedim_regression',
    datarange=20000,
    num_bins=5
)

newtask.dataload()
newtask.prepare()

newtask.summarise()
newtask.distribution()

newtask.write_to(
    '/mnt/data/newbenchmarkdata',
    'expression_strength_balanced'
)
```

---

## Example 2: One-Dimensional Classification

Suitable for tasks where each sample belongs to one class.

### Example input

```json
{"sequence":"ATGCATGC","label":"high"}
{"sequence":"CGTACGTA","label":"medium"}
{"sequence":"TTGCAAGC","label":"low"}
```

or

```json
{"sequence":"ATGCATGC","label":0}
{"sequence":"CGTACGTA","label":1}
{"sequence":"TTGCAAGC","label":2}
```

### Example code

```python
from datasetprepare import *

newtask = DataPrepare(
    task='promoter_classification',
    data_dir='/mnt/data/benchmark',
    labeltype='onedim_classification',
    datarange=10000
)

newtask.dataload()
newtask.prepare()

newtask.summarise()
newtask.distribution()

newtask.write_to(
    '/mnt/data/newbenchmarkdata',
    'promoter_classification_balanced'
)
```

---

## Example 3: Multidimensional Regression

Suitable for tasks with multiple continuous outputs.

### Example input

```json
{"sequence":"ATGCATGC","label":[1.25,0.43,-0.77]}
{"sequence":"CGTACGTA","label":[0.81,1.12,-1.20]}
{"sequence":"TTGCAAGC","label":[2.34,0.67,0.18]}
```

Example applications:

* Multi-property protein engineering
* Simultaneous prediction of expression, stability, and activity
* Multi-output regression benchmarks

### Example code

```python
from datasetprepare import *

newtask = DataPrepare(
    task='multi_property_prediction',
    data_dir='/mnt/data/benchmark',
    labeltype='multidim_regression',
    datarange=15000,
    num_bins=5
)

newtask.dataload()
newtask.prepare()

newtask.summarise()
newtask.distribution()

newtask.write_to(
    '/mnt/data/newbenchmarkdata',
    'multi_property_balanced'
)
```

---

## Example 4: Multidimensional Classification

Suitable for tasks with multiple classification labels per sample.

### Example input

```json
{"sequence":"ATGCATGC","label":[0,1,2]}
{"sequence":"CGTACGTA","label":[1,0,1]}
{"sequence":"TTGCAAGC","label":[2,2,0]}
```

Example applications:

* Multi-task prediction
* Multi-label biological annotation
* Simultaneous prediction of localization, function, and family

### Example code

```python
from datasetprepare import *

newtask = DataPrepare(
    task='protein_annotation',
    data_dir='/mnt/data/benchmark',
    labeltype='multidim_classification',
    datarange=12000
)

newtask.dataload()
newtask.prepare()

newtask.summarise()
newtask.distribution()

newtask.write_to(
    '/mnt/data/newbenchmarkdata',
    'protein_annotation_balanced'
)
```

## How the allocation algorithm works

The allocation logic is intentionally simple and transparent.

For one-dimensional labels:

1.  Count records in each class or regression bin.
2.  Sort classes/bins from rarest to most common.
3.  Estimate an average target number of records per class/bin.
4.  Add all records from underrepresented classes/bins.
5.  Sample up to the current average from larger classes/bins.
6.  Recalculate the average as records are added.
7.  Repeat for several rounds until `datarange` is reached or no more records can be added.

For multidimensional labels, the code treats each label dimension/class or label dimension/bin combination as a group and applies a similar selection strategy.

This does not guarantee a perfectly uniform distribution, especially when some classes or bins are very small, but it usually gives a more balanced subset than random sampling.

## Reproducibility

The code uses `numpy.random.permutation()` during loading and output split generation. To make the result reproducible, set a NumPy random seed before running the workflow:

``` python
np.random.seed([3, 1415])
```

## Notes and limitations

-   The script expects each JSONL record to contain a `label` field.
-   For sequence datasets, `summarise()` can report sequence length only if records contain a `sequence` field.
-   For regression tasks, bins are equal-width bins between the minimum and maximum label values.
-   If the original dataset is smaller than `datarange`, the script keeps the original dataset size.
-   Output split sizes are calculated using `int(ratio * datarange)`, so very small datasets or ratios that do not sum cleanly may leave a few selected records unused.
-   The default input file order is `eval.jsonl`, `test.jsonl`, then `train.jsonl`; all are pooled before re-splitting.
-   Existing output files with the same names will be overwritten.

## Minimal command-style script

You can also place the workflow in a small Python script, for example `run_prepare.py`:

``` python
import numpy as np
from datasetprepare import DataPrepare

np.random.seed([3, 1415])

newtask = DataPrepare(
    task='terminator_strength_protoplast',
    data_dir='/mnt/data/agront-benchmark',
    labeltype='onedim_regression',
    datarange=20000,
    num_bins=5
)

newtask.dataload()
newtask.prepare()
newtask.summarise()
print(newtask.distribution())
newtask.write_to('/mnt/data/newbenchmarkdata', 'terminator_strength_protoplast')
```

Run it with:

``` bash
python run_prepare.py
```
