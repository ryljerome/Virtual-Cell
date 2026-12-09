## Modeling a Virtual Cell in Python
The goal of this project was to learn more about pytorch by training a small neural network to predict how a cell's gene expression changes when a specific gene is perturbed. Given the average expression of unperturbed (control) cells and an embedding of the perturbed gene, the model predicts the resulting expression profile. Resources to complete this project were provided by [Maciej Piernik](https://www.youtube.com/@maciejpiernik) via Linkedin and YouTube.

### Workflow
The model reads only an embedding of the gene of interest, predicts the change in expression it causes from baseline, and adds that change to the average unperturbed (control) expression.

The raw count data is normalized to 10,000 per cell and then log-transformed with log1p. Only perturbed genes with an embedding are kept, and the top 2,000 highly variable genes (HVGs) are selected using training and control cells only, so the validation genes don't influence feature selection.

The training/validation split is done across perturbed genes, not across cells: 80% of the target genes go to training and 20% to validation (tests whether the model can predict the effect of perturbing a gene it has never seen)

Important methods applied here include pseudobulk and using the mean control expression as baseline: 
- pseudobulks averages all cells with the same perturbation into one pseudobulk profile, which reduces single-cell noise
- mean control expression serves as a reasonable starting point for every prediction to reduce cell-cycle effects and technical variation

The model itself: gene embedding → Linear(emb_dim, 512) → LayerNorm → GELU → Linear(512, expr_dim) → Δ expression
predicted expression = control expression + Δ
(The last layer starts at zero, the training script then sets its bias to mean(targets) − mean(control); that way the model starts by predicting the average perturbation and learns how each gene differs from it)

During training, the optimizer used is AdamW with learning rate 1e-3 and weight decay 1e-5, the scheduler is ReduceLROnPlateau which halves the learning rate after 3 epochs without validation improvement, and after 8 epochs without validation improvement training will stop early.
