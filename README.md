## Introduction

ferb is the transformer architecture written with JAX by hand, trained to solve differentiation problems from the Google Deepmind mathematics dataset. This is mainly a learning project to get me acquainted with both JAX and the transformer architecture.

## Acknowledgements

I found these resources extremely useful during the course of this project:

- The book [Deep Learning with JAX](https://www.manning.com/books/deep-learning-with-jax) by Grigory Sapunov.
- The [Attention Is All You Need](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf) paper.

## Model

The architecture used can be seen below.

![generated_image](./generated_image.jpeg)

**4** encoder and **4** decoder blocks were used, all multiheaded attention blocks had **6** attention heads each and $d_{\text{model}}$ was set to **384**, thus each attention head had a size of **64**. Overall, the model totalled around **17 million** parameters.

## Loss and Optimizer

Cross entropy loss was used to calculate the loss between the output logits and expected tokens.

An AdamW optimizer was used for parameter updates with $\beta_1$ = 0.9, $\beta_2$ = 0.98 and $\lambda$ = 0.01. A learning rate scheduler was used to determine the learning rate at each update step and it followed the formula:

$$
\text{lrate} = d_{\text{model}}^{-0.5} \cdot \min(\text{step\\_num}^{-0.5}, \text{step\\_num} \cdot \text{warmup\\_steps}^{-1.5})
$$

where $\text{warmup\\_steps}$ = 4000.

## Regularization

Dropout was employed at the final layer of every feed forward neural net, at the end of multiheaded attention blocks and right before the final matmul in attention heads, with all $p_{\text{drop}}$ = 0.1.

## Data

All of `calculus__differentiate.txt` from `train-easy`, `train-medium` and `train-hard` from the Google Deepmind mathematics dataset was used as training data. Half of `calculus__differentiate.txt` in `interpolate` was used as the validation set and the other half was used as the test set.

At every training step, **66** question and answer pairs were pulled from each difficulty, the questions were padded to a maximum length of **160** while the answers were padded to a maximum length of **32**. After padding, the pairs were then pooled and shuffled. The questions were then fed into encoder blocks as is while the answers were first truncated to a length of **31** before being fed into decoder blocks. The target answers naturally took a **1** token offset of input answers.

The data processing in each validation step followed closely but instead of a batch size of **198**, a batch size of **200** was pulled from the validation set at each step and there was no shuffling of the question-answer pairs.

## Results

Through **3** epochs, the training loss before the final update step in each epoch decreased from **0.00708** to **0.000844**. The validation loss decreased from **0.00203** to **0.0000950**. The validation accuracy increased from **0.990** to **0.999**.

In the final test set, the model got **4995** out of **5000** questions correct, the questions that it got wrong can be viewed in this [file](https://github.com/jundaemon/ferb/blob/main/interpolate_test.txt).

## Reproducibility

### Cloud TPU

If you would like to try out the scripts in this repository in the way I did it, there are some prerequisites that you would need to cover, they are:

- Having [Google Cloud SDK](https://docs.cloud.google.com/sdk/docs/install-sdk) installed.
- Downloading the Google Deepmind [mathematics dataset](https://github.com/google-deepmind/mathematics_dataset).

Once you have installed or downloaded everything that you need, you should first initialize your Google Cloud configuration using:

```bash
gcloud init
```

Then create a project and select that project using (you can use any name you want here):

```bash
gcloud projects create ferb-training
gcloud config set project ferb-training
```

Then enable the TPU API using (note that you need to have billing setup to do this, you can set it up through Google Cloud console):

```bash
gcloud services enable tpu.googleapis.com
```

Next, submit a flex-start request for a v5e TPU using (you can use any name you want here too):

```bash
gcloud alpha compute tpus queued-resources create ferb-tpu-qr \
  --node-id=ferb-tpu-node \
  --zone=us-west4-a \
  --accelerator-type=v5litepod-1 \
  --runtime-version=v2-alpha-tpuv5-lite \
  --provisioning-model=flex-start \
  --max-run-duration=4h \
  --valid-until-duration=2h
```

This will take some time to provision, you can check on when it's done provisioning using:

```bash
gcloud alpha compute tpus queued-resources describe ferb-tpu-qr --zone=us-west4-a
```

Once the status of your request shifts to `ACTIVE`, you can finally SSH into the VM using:

```bash
gcloud compute tpus tpu-vm ssh ferb-tpu-node --zone=us-west4-a
```

git is pre-installed in the VM, so you just clone the repository using:

```bash
git clone https://github.com/jundaemon/ferb.git
```

Now you need to transfer the dataset into the VM, you first exit the VM with `exit` and then copy the files over using:

```bash
gcloud compute tpus tpu-vm scp --recurse /path/to/dataset ferb-tpu-node:~/ferb/ --zone=us-west4-a
```

Once the files are transferred, SSH back into the VM and install [uv](https://docs.astral.sh/uv/getting-started/installation/) using:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
```

Change directory into `ferb` and install all dependencies using:

```bash
cd ferb
uv sync
```

With all dependencies installed, you would want to run the scripts in this order:

```bash
uv run src/split_valid_test.py
uv run src/train.py
uv run src/interpolate_test.py
```

Training and testing took roughly an hour based on my experience, once all of them are done running, you can exit the VM with `exit` and transfer the generated files back locally using:

```bash
gcloud compute tpus tpu-vm scp --recurse ferb-tpu-node:~/ferb/checkpoints ~/path/to/save/ --zone=us-west4-a
gcloud compute tpus tpu-vm scp --recurse ferb-tpu-node:~/ferb/plots ~/path/to/save/ --zone=us-west4-a
gcloud compute tpus tpu-vm scp --recurse ferb-tpu-node:~/ferb/interpolate_test.txt ~/path/to/save/ --zone=us-west4-a
```

### Local GPU

If you have a local GPU, you would uninstall the current JAX library used and install the corresponding backend for your GPU model. There are still prerequisites to cover, they are:

- Having [Python](https://www.python.org/downloads/) (>=3.15) installed.
- Having [uv](https://docs.astral.sh/uv/getting-started/installation/) (>=0.13.9) installed.
- Downloading the Google Deepmind [mathematics dataset](https://github.com/google-deepmind/mathematics_dataset).

First clone the repository and copy the dataset into `ferb`.

```bash
git clone https://github.com/jundaemon/ferb.git
mv /path/to/dataset ./ferb/
```

Change directory into `ferb` and install dependencies with:

```bash
cd ferb
uv sync
```

Uninstall the currently used JAX library and install the corresponding backend for your GPU (this snippet assumes CUDA 13, see this [link](https://docs.jax.dev/en/latest/installation.html) for the backend you should install).

```bash
uv remove "jax[tpu]"
uv add "jax[cuda13]"
```

You can then run the scripts in this order:

```bash
uv run src/split_valid_test.py
uv run src/train.py
uv run src/interpolate_test.py
```

## Final Notes

This repository will no longer be maintained moving forward mostly because it's a one off repository for learning. I will definitely be using pre-existing libraries when doing deep learning work with JAX moving forward, unless I find something else interesting that I want to build from scratch.
