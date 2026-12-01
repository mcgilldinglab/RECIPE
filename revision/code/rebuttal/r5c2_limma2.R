# T18 (7 Nov): two-group limma (design ~0 + group, contrast B - A, eBayes, BH), as figs_v2/log2fc_concordance_Bfull.py LIMMA_R.
# Input CSV: rows = proteins, columns = samples; a[2] = comma-separated group labels (A/B) in column order; output topTable.
suppressPackageStartupMessages(library(limma))
a <- commandArgs(trailingOnly = TRUE)
x <- as.matrix(read.csv(a[1], row.names = 1, check.names = FALSE))
g <- factor(strsplit(a[2], ",")[[1]], levels = c("A", "B"))
d <- model.matrix(~0 + g); colnames(d) <- levels(g)
f <- eBayes(contrasts.fit(lmFit(x, d), makeContrasts(B - A, levels = d)))
write.csv(topTable(f, coef = 1, number = Inf, adjust.method = "BH", sort.by = "none"), a[3])
