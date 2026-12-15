# Gradient Accumulation Benchmark: `1x8` vs `2x4` vs `4x2`

An empirical benchmark evaluating how different combinations of `per_device_train_batch_size` and `gradient_accumulation_steps` affect convergence, training speed, and peak GPU memory under a fixed **effective batch size of 8** using Hugging Face `Trainer`

**Kaggle Notebook:** [Open on Kaggle](https://www.kaggle.com/code/dinmiax/gradient-accumulation-benchmark-1x8-vs-2x4-vs-4x2)

## Experiment Setup

* **Model:** `google-bert/bert-base-uncased`
* **Dataset:** `stanfordnlp/imdb` (800 train / 200 validation samples, `max_length=256`)
* **Training:** 2 epochs (200 optimizer steps), `lr=2e-5`, `fp16=True`
* **Hardware:** 2× NVIDIA Tesla T4 (32 GB VRAM)

## Results

| Regime (`batch × accum`) | Effective Batch | Validation Loss | Training Time (s) | Peak VRAM (MB) | Speedup vs `1x8` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`1x8`** | 8 | 0.2724 | 74.5 | 2015.5 | 1.00x |
| **`2x4`** | 8 | 0.2867 | 44.5 | 2114.4 | 1.67x |
| **`4x2`** | 8 | 0.2711 | 35.6 | 2339.1 | 2.09x |

![Learning Curves](learning_curves.png)

## What we saw
1. All three runs ended up in roughly the same place on validation loss (`~0.27–0.29`). The `2x4` run was a bit worse, but with this sample size we would not read too much into that. BERT uses `LayerNorm`, not `BatchNorm`, so small micro-batches did not seem to hurt final generalization here
2. The speed difference is much more obvious. Going from micro-batch size 1 to 4 cut training time from `74.5s` to `35.6s`, about `2.1x`. That is mostly better GPU utilization and less per-step overhead.
3. VRAM went up as expected: `2015.5 MB` for `1x8`, `2114.4 MB` for `2x4`, and `2339.1 MB` for `4x2`. So the `4x2` run costs about `324 MB `more, roughly `16%`
4. One Hugging Face Trainer detail is worth knowing: in transformers 5.x, Trainer defaults to `model_accepts_loss_kwargs=True`. When the model returns a mean-reduced loss, the logged training loss can scale with `gradient_accumulation_steps`. If you want logged loss to be normalized the same way across accumulation settings, set `trainer.model_accepts_loss_kwargs = False`.

**Practical takeaway**: fill VRAM with the largest `per_device_train_batch_size` you can, then use gradient accumulation only to reach the effective batch size you want. In this run, `4x2` was the fastest, but it also used the most memory
