# DEP (limma) + RRHO for Fig. 3c-e, following riboseq差异基因.R and rrho plot.R (human, unknown proteins).
# before = real MS (NC1-3 vs KD1-3, log2-median normalized); after = predictions (rKD1/2_pred vs rNC1/2_pred).
# Significant: P.Value < 0.05 and |logFC| > 0.25; down = logFC < -0.25, up = logFC > 0.25.
# RRHO: lists ranked by logFC, alternative two.sided, non-finite hypermat values -> 750 (as in rrho plot.R).
# Usage: Rscript dep_rrho.R pred_seedN.csv OUTDIR
suppressMessages({library(limma); library(RRHO)})
args <- commandArgs(trailingOnly = TRUE)
df <- read.csv(args[1]); out <- args[2]; dir.create(out, showWarnings = FALSE, recursive = TRUE)
rownames(df) <- df$transcript_id

run_limma <- function(expr, cond) {
  design <- model.matrix(~0 + factor(cond)); colnames(design) <- levels(factor(cond))
  fit <- eBayes(contrasts.fit(lmFit(expr, design), makeContrasts("KD-NC", levels = design)))
  na.omit(topTable(fit, coef = 1, n = Inf))
}
before <- run_limma(df[, c("NC1", "NC2", "NC3", "KD1", "KD2", "KD3")], c("NC", "NC", "NC", "KD", "KD", "KD"))
after  <- run_limma(df[, c("rKD1_pred", "rKD2_pred", "rNC1_pred", "rNC2_pred")], c("KD", "KD", "NC", "NC"))
write.csv(before, file.path(out, "before_DEG.csv")); write.csv(after, file.path(out, "after_DEG.csv"))

sig <- function(t) t[t$P.Value < 0.05 & abs(t$logFC) > 0.25, ]
bs <- sig(before); as <- sig(after)
sets <- list(before_down = rownames(bs)[bs$logFC < -0.25], after_down = rownames(as)[as$logFC < -0.25],
             before_up = rownames(bs)[bs$logFC > 0.25], after_up = rownames(as)[as$logFC > 0.25])
for (n in names(sets)) writeLines(sets[[n]], file.path(out, paste0(n, ".txt")))
N <- nrow(df)
summ <- data.frame(set = c("down", "up"),
  n_before = c(length(sets$before_down), length(sets$before_up)),
  n_after = c(length(sets$after_down), length(sets$after_up)),
  overlap = c(length(intersect(sets$before_down, sets$after_down)), length(intersect(sets$before_up, sets$after_up))))
summ$hyper_p <- with(summ, phyper(overlap - 1, n_before, N - n_before, n_after, lower.tail = FALSE))
write.csv(summ, file.path(out, "dep_overlap.csv"), row.names = FALSE); print(summ)

genes <- rownames(before)
b <- data.frame(Gene = genes, logFC = before[genes, "logFC"])
a <- data.frame(Gene = genes, logFC = after[genes, "logFC"])
rr <- RRHO(b[order(b$logFC, decreasing = TRUE), ], a[order(a$logFC, decreasing = TRUE), ], alternative = "two.sided")
hm <- rr$hypermat; hm[!is.finite(hm)] <- 750
write.csv(hm, file.path(out, "rrho_hypermat.csv"), row.names = FALSE)
cat("RRHO max", max(hm), "stepsize", rr$stepsize, "\n")
